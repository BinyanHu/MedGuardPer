import numpy as np
import tensorflow as tf
from absl import flags, logging

from utils import assign_aggregate_models, batch_assign_variables

from . import FedAvg, FederatedAttack


class Krum(FedAvg, FederatedAttack):
    @classmethod
    def define_flags(cls):
        super().define_flags()
        flags.DEFINE_bool('multi_krum', True,
                          help='Multi-Krum.')

    def aggregate_model(self):
        ''' Aggregate `self.sitewise_model_vars` -> self.global_model_vars
        '''
        NUM_SITES = self.NUM_SITES
        SITE_NAMES = self.SITE_NAMES
        MODE = self.ROBUST_AGG_MODE
        NUM_BAD = len(self.BAD_SITES)
        NUM_GOOD = NUM_SITES - NUM_BAD - 2
        assert NUM_GOOD > 0

        sitewise_model_vars = self.sitewise_model_vars
        global_model_vars = self.global_model_vars
        mutual_dists = [[0 if i_other == i_self else None for i_other in range(NUM_SITES)] for i_self in range(NUM_SITES)]
        sitewise_scores = []
        for i in range(NUM_SITES):
            curr_dists = []
            for k in range(NUM_SITES):
                if k == i:
                    continue
                elif k > i:
                    dist = tf.add_n([
                        tf.reduce_sum((var_i - var_k)**2)
                        for var_i, var_k in zip(sitewise_model_vars[i], sitewise_model_vars[k], strict=True)
                    ])
                    mutual_dists[i][k] = dist
                else:
                    dist = mutual_dists[i][k] = mutual_dists[k][i]
                curr_dists.append(dist)
            sitewise_scores.append(tf.reduce_sum(tf.sort(curr_dists)[:NUM_GOOD]))
        logging.info(f'mutual_dists:\n{np.array(mutual_dists)}')

        for site, score in zip(self.SITE_NAMES, sitewise_scores, strict=True):
            tf.summary.scalar(f'krum_score/{site}', score)
        logging.info(f'Sitewise scores: {np.array(sitewise_scores)}')
        logging.info(f'Worst site: {tf.argmax(sitewise_scores).numpy()}.')

        if not self.MULTI_KRUM:
            i_best_site = tf.argmin(sitewise_scores).numpy()
            logging.info(f'{MODE!r} selects site {i_best_site} {SITE_NAMES[i_best_site]}')
            batch_assign_variables(global_model_vars, sitewise_model_vars[i_best_site])
        else:
            i_good_sites = tf.argsort(sitewise_scores)[:NUM_SITES-NUM_BAD].numpy()
            logging.info(f'{MODE!r} selects sites {i_good_sites} {[SITE_NAMES[i_site] for i_site in i_good_sites]}')
            sitewise_agg_rate = self.get_agg_rates()
            sitewise_agg_rate = np.array([sitewise_agg_rate[i_site] for i_site in i_good_sites])
            sitewise_agg_rate /= sitewise_agg_rate.sum()
            print('sitewise_agg_rate:', sitewise_agg_rate)
            assign_aggregate_models(
                global_model_vars,
                [sitewise_model_vars[i_site] for i_site in i_good_sites],
                sitewise_agg_rate,
            )
