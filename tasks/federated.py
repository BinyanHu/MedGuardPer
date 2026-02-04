import tensorflow as tf
import tensorflow_datasets as tfds
from absl import flags, logging
from absl.flags import FLAGS
from research.utils import batch_assign_variables, batch_get_values, clone_variables
from tensorflow import Tensor, Variable

from . import TEST, TRAIN, VALID, MedicalImageSegmentation


class Federated(MedicalImageSegmentation):
    ''' Base class for federated medical image segmentation

    Learning with multi-site data and site-specific models and training processes.
    In addition to `self.model`, build a model for each site.

    Train and test `self.sitewise_model`
    '''

    mode_2_steps: dict[str, int | list[int]]

    @classmethod
    def define_flags(cls):
        super().define_flags()
        flags.DEFINE_list('site_names', [],
                          help='Name of each site.')
        flags.DEFINE_integer('agg_freq', -1,
                             upper_bound=0,
                             help='Interval for aggregation (communication). 0 means disable aggregation (for debug). Positive value means steps. Negative value means epochs.')

    @classmethod
    def parse_flags(cls):
        super().parse_flags()
        cls.NUM_SITES = len(FLAGS.site_names)
        assert len(FLAGS.train_instr.split('+')) == cls.NUM_SITES
        assert len(FLAGS.valid_instr.split('+')) == cls.NUM_SITES
        assert len(FLAGS.test_instr.split('+')) == cls.NUM_SITES

    def build_data(self):
        ...

    def build_model(self):
        ''' Build one `model`, `sitewise_model`, and `sitewise_model_vars`.
        '''
        backbone_params, unet_params = self.get_model_params()
        backbone_name, unet_name = backbone_params['name'], unet_params['name']
        self.model = self.get_model(
            backbone_params | dict(name=backbone_name+'_one'),
            unet_params | dict(name=unet_name+'_one')
        )
        self.one_model_vars: list[Variable] = self.model.variables

        self.sitewise_model_vars = self._get_sitewise_vars(self.one_model_vars)
        logging.info(f'# model variables per site: {[len(model_vars) for model_vars in self.sitewise_model_vars]}.')

    def build_optimizer(self):
        ''' Build site-wise optimizer and variable shortcuts
        '''
        self.optimizer = self.get_optimizer(self.get_lr(), steps_per_epoch=self.mode_2_steps[TRAIN][0])
        self.optimizer.build([var for var in self.one_model_vars if var.trainable])
        self.one_vars = self.one_model_vars + self.optimizer.variables

        self.sitewise_optimizer_vars = self._get_sitewise_vars(self.optimizer.variables)

        self.sitewise_vars = [
            model_vars + optimizer_vars
            for model_vars, optimizer_vars in zip(self.sitewise_model_vars, self.sitewise_optimizer_vars, strict=True)
        ]
        logging.info(f'# variables per site: {[len(variables) for variables in self.sitewise_vars]}.')

    def run_train_core(self):
        ''' Site-wise local train.
        '''
        epoch = self.epoch
        one_vars = self.one_vars
        init_epoch = tf.convert_to_tensor(epoch)

        sitewise_log = []

        for i_site, site in enumerate(self.SITE_NAMES):
            logging.info(f'Training for {site}.')

            curr_vars = self.sitewise_vars[i_site]
            batch_assign_variables(one_vars, curr_vars)

            self.reset_metrics()
            epoch.assign(init_epoch)
            self.train_epoch(i_site)

            batch_assign_variables(curr_vars, one_vars)

            sitewise_log.append(self.get_log())

        return self.handle_sitewise_log(sitewise_log)

    def train_epoch(self, i_site):
        epoch = self.epoch
        train_step = self.mode_2_step_func[TRAIN]
        steps = self.mode_2_steps[TRAIN][i_site]
        data_iter = self.mode_2_data_iter[TRAIN][f'train_{i_site}']

        for _ in self.iter_epochs():
            for _ in self.iter_steps(steps):
                train_step(next(data_iter))
            epoch.assign_add(1)

    def train_step(self, examples: dict[str, Tensor]):
        metrics = {}

        var_list = self.model.trainable_variables
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(var_list)
            logits = self.model(examples['image'], training=True)
            loss = self.handle_seg_loss(examples, logits, metrics=metrics)

        self.minimize(tape=tape, loss=loss, var_list=var_list)

        self.update_metrics(values=metrics)

    def run_test_core(self):
        ''' Test site-wise models.
        '''
        sitewise_log = []

        for i_site, site in enumerate(self.SITE_NAMES):
            logging.info(f'Testing for {site}.')

            batch_assign_variables(self.one_model_vars, self.sitewise_model_vars[i_site])

            self.reset_metrics()
            self.test_epoch(i_site)

            sitewise_log.append(self.get_log())

        return self.handle_sitewise_log(sitewise_log)

    def test_epoch(self, i_site, modes=(VALID, TEST)):
        test_step = self.mode_2_step_func[TEST]
        for mode in (modes,) if isinstance(modes, str) else modes:
            if mode not in self.mode_2_dataset:
                continue
            self.mode = mode
            data_iter = iter(self.mode_2_dataset[mode][f'{mode}_{i_site}'])
            steps = self.mode_2_steps[mode][i_site]
            for step in self.iter_steps(steps):
                try:
                    test_step(next(data_iter), mode)
                except (tf.errors.OutOfRangeError, StopIteration):
                    logging.warning('Test early stops: %s/%s', step, steps)
                    break
        self.mode = TEST  # NOTE Ensure correct dir

    def handle_sitewise_log(self, sitewise_log: list[dict[str, Tensor]], site_names=None):
        all_log = {}
        site_names = site_names or self.SITE_NAMES
        num_sites = len(site_names)
        for site, log in zip(site_names, sitewise_log):
            site_log = {f'{site}_{name}': val for name, val in log.items()}
            if all_log:
                all_log |= site_log
                for name, val in log.items():
                    all_log[name] += val
            else:
                all_log = log | site_log

        for name in sitewise_log[0]:
            all_log[name] /= num_sites

        return all_log

    def _get_sitewise_vars(self, one_vars, suffix=''):
        return [
            clone_variables(one_vars, suffix=f'_{i_site}{suffix}')
            for i_site in range(self.NUM_SITES)
        ]


class FederatedPersonalized(Federated):
    def build_model(self):
        super().build_model()
        self.sitewise_per_model_vars = self._get_sitewise_vars(self.one_model_vars, suffix='_per')

    def run_test_core(self):
        ''' Test site-wise personalized models
        '''
        sitewise_log = []

        for i_site, site in enumerate(self.SITE_NAMES):
            logging.info(f"Testing {site}'s personalized model.")
            batch_assign_variables(self.one_model_vars, self.sitewise_per_model_vars[i_site])
            self.reset_metrics()
            self.test_epoch(i_site)
            sitewise_log.append(self.get_log())

        return self.handle_sitewise_log(sitewise_log)
