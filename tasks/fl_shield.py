import numpy as np
import tensorflow as tf
import tf_keras
from absl import flags, logging
from numpy import ndarray
from research.federated.tasks import FedAvg
from scipy.cluster.vq import kmeans2

from utils import assign_aggregate_models, assign_aggregate_models_from_updates, batch_assign_variables, vector_from_variables

from . import TEST, TRAIN, VALID, FederatedAttack


class FLShield(FedAvg, FederatedAttack):
    @classmethod
    def define_flags(cls):
        super().define_flags()
        flags.DEFINE_bool('lipc', True,
                          help='Loss impact per class (or mean over all classes)?')
        flags.DEFINE_string('robust_center', 'kmeans',
                            help='How to obtain the robust center given noisy validation results?')

    def build_data(self, mode_2_instruction):
        if TRAIN in mode_2_instruction:
            mode_2_instruction[VALID] = self.VALID_INSTR
        super().build_data(mode_2_instruction)

    def build_optimizer(self):
        super().build_optimizer()
        self.sitewise_update = self._get_sitewise_vars(self.one_model_vars, suffix='_update')

    def aggregate_model(self):
        SITE_NAMES = self.SITE_NAMES
        NUM_SITES = self.NUM_SITES
        N_BAD = len(self.I_BAD_SITES)
        OTHERS_RATE = 0.25
        EPS = tf_keras.backend.epsilon()

        batch_assign_variables(self.one_model_vars, self.global_model_vars)
        sitewise_classwise_glob_loss = [
            self.run_valid(i_site)
            for i_site in range(NUM_SITES)
        ]

        sitewise_update_vector: list[ndarray] = []
        for i_site in range(NUM_SITES):
            for update, var, glob_var in zip(
                self.sitewise_update[i_site], self.sitewise_model_vars[i_site], self.global_model_vars,
                strict=True
            ):
                update.assign(var - glob_var)
            sitewise_update_vector.append(vector_from_variables(self.sitewise_update[i_site]).numpy())
        sitewise_norm = [
            np.linalg.norm(update_vector) for update_vector in sitewise_update_vector
        ]
        mutual_cossim_matrix = get_mutual_cossim_matrix(sitewise_update_vector, sitewise_norm)

        validatorwise_sitewise_classwise_repr_loss_descend: list[list[ndarray]] = []
        for i_site, site in enumerate(SITE_NAMES):
            agg_rates = np.maximum(0, mutual_cossim_matrix[i_site])
            agg_rates *= np.minimum(1, sitewise_norm[i_site] / sitewise_norm)
            other_agg_rates = [agg_rates[i_other_site] for i_other_site in range(NUM_SITES) if i_other_site != i_site]
            other_agg_rates = np.array(other_agg_rates)
            other_agg_rates[~np.isfinite(other_agg_rates)] = EPS
            other_agg_rates = np.maximum(EPS, other_agg_rates)
            other_agg_rates = OTHERS_RATE * other_agg_rates / np.sum(other_agg_rates)
            agg_rates = other_agg_rates.tolist()
            agg_rates.insert(i_site, 1-OTHERS_RATE)
            agg_rates = np.array(agg_rates)
            logging.info(f'Representative model for {i_site} {site}: {agg_rates}')

            assign_aggregate_models_from_updates(
                self.one_model_vars,
                self.global_model_vars,
                self.sitewise_update,
                agg_rates
            )
            validatorwise_sitewise_classwise_repr_loss_descend.append([
                sitewise_classwise_glob_loss[i_site] - self.run_valid(i_site)
                for i_site in range(NUM_SITES)
            ])
        repr_loss_descends = np.array(validatorwise_sitewise_classwise_repr_loss_descend)  # (NNC)

        # Find robust good center
        repr_loss_descends = repr_loss_descends.reshape(NUM_SITES, -1)
        logging.info(f'repr_loss_descends:\n{repr_loss_descends}')
        if self.ROBUST_CENTER == 'kmeans':
            centroids, labels = kmeans2(repr_loss_descends, 2, minit='points', iter=100)
            logging.info(f'centroids:\n{centroids}')
            logging.info(f'labels: {labels}')
            good_label = np.round(np.mean(labels)).astype(int)
            good_center = centroids[good_label]
        else:
            good_center = np.median(repr_loss_descends, axis=0)
        logging.info(f'good_center: {good_center}')

        if self.LIPC:
            sitewise_classwise_loss_descend = good_center.reshape(NUM_SITES, -1)
            sitewise_worst_loss_descend = np.min(sitewise_classwise_loss_descend, axis=1)  # worst per class
        else:
            assert good_center.shape == (NUM_SITES,)
            sitewise_worst_loss_descend = good_center
        logging.info(f'sitewise_worst_loss_descend: {sitewise_worst_loss_descend}')
        for i_site, site in enumerate(SITE_NAMES):
            tf.summary.scalar(f'worst_loss_descend/{site}', sitewise_worst_loss_descend[i_site])
        i_bad_sites = np.argsort(sitewise_worst_loss_descend)[:N_BAD]
        logging.info(f'i_bad_sites: {i_bad_sites} {[SITE_NAMES[i] for i in i_bad_sites]}')

        median_norm = np.median(sitewise_norm)
        agg_rates = np.array([0. if i_site in i_bad_sites else np.minimum(median_norm/norm, 1) for i_site, norm in enumerate(sitewise_norm)])
        agg_rates[~np.isfinite(agg_rates)] = EPS
        agg_rates /= agg_rates.sum()

        assign_aggregate_models(
            self.global_model_vars,
            self.sitewise_model_vars,
            agg_rates,
        )
        logging.info(f'Final agg_rates: {agg_rates}')
        for i_site, site in enumerate(SITE_NAMES):
            tf.summary.scalar(f'agg_rate/{site}', agg_rates[i_site])

    def on_mode_begin(self):
        super().on_mode_begin()
        if self.has_train_process:
            self.build_test_step_func()
            self.regist_metrics(*[
                f'loss_valid/dice_loss/{class_name}'
                for class_name in self.data_loader[VALID][f'{VALID}_0'].fg_class_names
            ])

    def run_valid(self, i_site):
        test_step = self.mode_2_step_func[TEST]
        meters = [
            self._mean_metrics[f'loss_valid/dice_loss/{class_name}']
            for class_name in self.data_loader[VALID][f'{VALID}_{i_site}'].fg_class_names
        ]
        for m in meters:
            m.reset_state()

        data_iter = iter(self.mode_2_dataset[VALID][f'{VALID}_{i_site}'])
        for _ in self.iter_steps(self.mode_2_steps[VALID][i_site]):
            test_step(next(data_iter), VALID, do_loss=True, do_metrics=False)

        metrics = np.array([m.result().numpy() for m in meters])
        if not self.LIPC:
            metrics = metrics.mean()
        for m in meters:
            m.reset_state()
        return metrics


def get_mutual_cossim_matrix(sitewise_update: ndarray, sitewise_norm: ndarray):
    NUM_SITES = len(sitewise_norm)
    mutual_cossim_matrix = [[1.] * NUM_SITES for _ in range(NUM_SITES)]
    for i_self in range(NUM_SITES):
        for i_other in range(NUM_SITES):
            if i_self < i_other:
                cossim = np.sum(
                    sitewise_update[i_self] * sitewise_update[i_other]
                    / (sitewise_norm[i_self] * sitewise_norm[i_other])
                )
            elif i_self > i_other:
                cossim = mutual_cossim_matrix[i_other][i_self]
            else:
                cossim = 1.
            mutual_cossim_matrix[i_self][i_other] = cossim
    return mutual_cossim_matrix
