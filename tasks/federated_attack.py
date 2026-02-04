import tensorflow as tf
from absl import flags, logging
from absl.flags import FLAGS

from data import LabelDilate, LabelFlip
from utils import batch_assign_variables, values_from_vector, vector_from_variables

from . import Federated
from .medical_image_segmentation import TEST


class FederatedAttack(Federated):
    ''' Base class for federated learning with poisoning attacks.
    '''

    @classmethod
    def define_flags(cls):
        super().define_flags()
        flags.DEFINE_list('i_bad_sites', [],
                          help='List of bad site indices.')
        flags.DEFINE_string('attack', 'labelflip',
                            help='Attack type.')
        flags.DEFINE_integer('dilation', 10,
                             lower_bound=0, upper_bound=256,
                             help='Dilation of mask for label dilation attack.')

    @classmethod
    def parse_flags(cls):
        super().parse_flags()
        FLAGS.i_bad_sites = list(map(int, FLAGS.i_bad_sites))
        cls.MODEL_POISON = FLAGS.attack in ['minmax']

    def preprocess_data(self):
        super().preprocess_data()

        SITE_NAMES = self.SITE_NAMES
        NUM_SITES = self.NUM_SITES
        I_BAD_SITES = self.I_BAD_SITES
        N_BAD = len(I_BAD_SITES)
        ATTACK = self.ATTACK

        self.I_BAD_SITES = I_BAD_SITES
        self.I_GOOD_SITES = [i for i in range(NUM_SITES) if i not in I_BAD_SITES]
        self.BAD_SITES = [SITE_NAMES[i] for i in I_BAD_SITES]
        self.GOOD_SITES = [SITE_NAMES[i] for i in self.I_GOOD_SITES]

        if N_BAD == 0:
            return
        if self.MODEL_POISON:
            return

        for mode, mode_loader in self.data_loader.items():
            if mode is TEST:  # Test set cannot be corrupted as we consider attacks.
                continue
            for i_site, site_loader in enumerate(mode_loader):
                if i_site in I_BAD_SITES:
                    if ATTACK == 'labelflip':
                        attack_transform = LabelFlip(
                            keys=self.get_label_keys(site_loader),
                            data_loader=site_loader,
                        )
                    elif ATTACK == 'dilate':
                        attack_transform = LabelDilate(
                            keys=self.get_label_keys(site_loader),
                            dilation=self.DILATION,
                        )
                    else:
                        raise NotImplementedError(ATTACK)
                    logging.info(f"Site{i_site}'s {mode} data affected by {ATTACK}.")
                    site_loader.transform(attack_transform)

    def run_train_core(self):
        ''' Site-wise local train.
        '''
        AGG_FREQ = self.AGG_FREQ
        ATTACK = self.ATTACK
        MODEL_POISON = self.MODEL_POISON
        I_BAD_SITES = self.I_BAD_SITES

        epoch = self.epoch
        one_vars = self.one_vars

        sitewise_log = []

        init_epoch = tf.convert_to_tensor(epoch)
        for i_site, site in enumerate(self.SITE_NAMES):
            if MODEL_POISON and (i_site in I_BAD_SITES):
                continue
            logging.info(f'Training for {site}.')
            batch_assign_variables(one_vars, self.sitewise_vars[i_site])
            self.reset_metrics()
            epoch.assign(init_epoch)
            self.train_epoch(i_site)
            batch_assign_variables(self.sitewise_vars[i_site], one_vars)
            sitewise_log.append(self.get_log())

        if (AGG_FREQ < 0) and (self.epoch % AGG_FREQ == 0):
            if MODEL_POISON:
                logging.info(f'Mount {ATTACK} attack.')
                if ATTACK == 'minmax':
                    good_sitewise_vector = tf.stack(self.get_good_sitewise_vector())

                    distances = []
                    for vector in good_sitewise_vector:
                        distances.append(tf.norm(good_sitewise_vector - vector, axis=1))
                    distances = tf.stack(distances)
                    tf.print(distances)
                    max_distance = tf.reduce_max(distances)
                    del distances

                    lmd = 10.
                    threshold_diff = 1e-5
                    lmd_fail = lmd
                    lmd_succ = 0.
                    good_vector_mean = tf.reduce_mean(good_sitewise_vector, axis=0)
                    good_vector_std = tf.math.reduce_std(good_sitewise_vector, axis=0)
                    while tf.math.abs(lmd_succ - lmd) > threshold_diff:
                        bad_vector = good_vector_mean - lmd * good_vector_std
                        distance = tf.norm(good_sitewise_vector - bad_vector, axis=1)
                        max_d = tf.reduce_max(distance)
                        
                        if max_d <= max_distance:
                            # print('successful lmd is ', lmd)
                            lmd_succ = lmd
                            lmd = lmd + lmd_fail / 2
                        else:
                            lmd = lmd - lmd_fail / 2
                        lmd_fail = lmd_fail / 2
                        tf.print(lmd, lmd_succ, lmd_fail)

                    bad_vector = good_vector_mean - lmd_succ * good_vector_std

                    # # Verify distances to the bad one
                    # tf.print(tf.norm(good_sitewise_vector - bad_vector, axis=1), '(bad)')

                    bad_vals = values_from_vector(bad_vector, self.one_model_vars)
                    for i_site in self.I_BAD_SITES:
                        batch_assign_variables(self.sitewise_model_vars[i_site], bad_vals)
                else:
                    raise NotImplementedError(ATTACK)

        return self.handle_sitewise_log(sitewise_log, self.GOOD_SITES), {}

    def get_good_sitewise_vector(self):
        return [
            vector_from_variables(model_vars)
            for i_site, model_vars in enumerate(self.sitewise_model_vars)
            if i_site in self.I_GOOD_SITES
        ]
