import numpy as np
import tensorflow as tf
import tf_keras
from absl import flags, logging
from tensorflow import Tensor, Variable

from utils import (aggregate_models, assign_aggregate_models, batch_assign_variables, clone_variables, model_ref_2_entry,
                   set_model_with_src_variables, set_model_with_values)

from . import META, FederatedAttack, FederatedPersonalized


class MedGuardPer(FederatedPersonalized, FederatedAttack):
    @classmethod
    def define_flags(cls):
        super().define_flags()
        flags.DEFINE_integer('num_interm', 2,
                             lower_bound=1,
                             help='(M) Agg ? intermidiate models for each site in a round')
        flags.DEFINE_float('lmd2', 0.3,
                           lower_bound=0,
                           help='Base perturbation rate for evolutionary exploration.')
        flags.DEFINE_integer('pop_rounds', 3,
                             lower_bound=0,
                             help='(R_pop) ? past rounds to generate stage 1 agg rate population.')
        flags.DEFINE_float('lmd1', 0.3,
                           lower_bound=0,
                           help='Penalize only learning from self when solving agg rates.')

    def build_optimizer(self):
        super().build_optimizer()
        NUM_SITES = self.NUM_SITES
        NUM_INTERM = self.NUM_INTERM
        POP_ROUNDS = self.POP_ROUNDS

        # stage1 utils
        self.stage1_interm_agg_rates = [  # stage-1 agg rates for each intermediate model
            Variable(tf.zeros([NUM_SITES]), name=f'agg_rates_{i_agg}')
            for i_agg in range(NUM_INTERM)
        ]
        self.stage1_interm_model_vars = [  # stage-1 agg models, [interm0, interm1, local]
            clone_variables(self.one_model_vars, suffix=f'_agg_{i_model}')
            for i_model in range(NUM_INTERM+1)
        ]
        self.past_stage1_interm_agg_rates = Variable(tf.zeros([POP_ROUNDS * NUM_INTERM, NUM_SITES]), name='past_stage1_interm_agg_rates')
        self.past_stage1_interm_scores = Variable(tf.zeros([POP_ROUNDS * NUM_INTERM]), name='past_stage1_interm_scores')

        # stage2 utils
        self.ref_2_entry = model_ref_2_entry(self.model)
        # stage-2 (one) agg rates
        self.stage2_one_agg_var = Variable(tf.zeros([NUM_INTERM+1], name='stage2_agg_var_one'))
        # [i_self, i_other]
        self.sitewise_per_agg_rates = [
            Variable(tf.ones(NUM_SITES) / NUM_SITES, name=f'sitewise_per_agg_rates_{i_site}')
            for i_site in range(NUM_SITES)
        ]
        self.meta_optimizer = tf_keras.optimizers.SGD(
            learning_rate=0.1,
            momentum=0.9,
        )
        self.meta_optimizer.build([self.stage2_one_agg_var])
        self.meta_optimizer_vars = self.meta_optimizer.variables

    def run_train_core(self):
        ''' Sit-wise local train with sync and agg.
        '''
        NUM_SITES = self.NUM_SITES
        AGG_FREQ = self.AGG_FREQ

        epoch = self.epoch

        if (AGG_FREQ < 0) and (epoch % AGG_FREQ == 0):
            logging.info('Sync triggered. model <- per model')
            for i_site in range(NUM_SITES):
                batch_assign_variables(self.sitewise_model_vars[i_site], self.sitewise_per_model_vars[i_site])

        log, _ = super().run_train_core()

        if (AGG_FREQ < 0) and (epoch % AGG_FREQ == 0):
            logging.info('Agg & personalization triggered.')
            self.aggregate_and_personalize_model()

        return log, {}

    def aggregate_and_personalize_model(self):
        ''' Aggregate
        `sitewise_model_vars[j!=i] -> one_agg_model_vars`,
        `sitewise_model_vars[i] + ? one_agg_model_vars -> one_per_model_vars`.
        '''
        SITE_NAMES = self.SITE_NAMES
        NUM_SITES = self.NUM_SITES
        NUM_INTERM = self.NUM_INTERM
        POP_ROUNDS = self.POP_ROUNDS

        self.stage1_aggregate_model()

        sitewise_stage2_agg_rates = self.stage2_aggregate_model()

        # Reconstruct site-mutual contributions
        sitewise_stage2_interm_rates = []
        for i_site, site in enumerate(SITE_NAMES):
            stage2_agg_rates = sitewise_stage2_agg_rates[i_site]
            sitewise_stage2_interm_rates.append(stage2_agg_rates[:NUM_INTERM].numpy())

            # calc and store site-mutual contribution rates
            stage1_agg_rates = [
                *self.stage1_interm_agg_rates,
                [1. if i == i_site else 0. for i in range(NUM_SITES)]
            ]
            per_agg_rates = tf.einsum(
                'a,ab->b',
                stage2_agg_rates, tf.stack(stage1_agg_rates),
            )
            self.sitewise_per_agg_rates[i_site].assign(per_agg_rates)
            for i_other_site, other_site in enumerate(SITE_NAMES):
                print(f'agg_rate/{site}/{other_site}', per_agg_rates[i_other_site])

        logging.info(f'Mutual contribution:\n{np.array(self.sitewise_per_agg_rates)}')

        # Update past stage1 interm agg rates and scores
        sitewise_stage2_interm_rates = np.array(sitewise_stage2_interm_rates)
        stage1_interm_scores = np.median(sitewise_stage2_interm_rates, axis=0)
        logging.info(f'Stage1 agg rate scores:\n{sitewise_stage2_interm_rates}')
        logging.info(f'Stage1 agg rate scores: {stage1_interm_scores}')

        NUM_INTERM_RATES = POP_ROUNDS * NUM_INTERM
        start_index = ((self.epoch_int // -self.AGG_FREQ - 1) * NUM_INTERM) % NUM_INTERM_RATES
        # logging.info(f'start_index: {start_index}')
        for i_agg, (agg_rates, score) in enumerate(zip(self.stage1_interm_agg_rates, stage1_interm_scores, strict=True)):
            i = start_index+i_agg % NUM_INTERM_RATES
            self.past_stage1_interm_agg_rates[i].assign(agg_rates)
            self.past_stage1_interm_scores[i].assign(score)

    def stage1_aggregate_model(self):
        NUM_SITES = self.NUM_SITES
        NUM_INTERM = self.NUM_INTERM

        # Server determine stage 1 agg rates
        if self.epoch == 0:
            stage1_interm_agg_rates = np.random.dirichlet(np.ones(NUM_SITES), size=NUM_INTERM).astype(np.float32)
        else:
            logging.info(f'Past agg rates:\n{self.past_stage1_interm_agg_rates.numpy()}')
            logging.info(f'Past agg score: {self.past_stage1_interm_scores.numpy()}')
            best_indices = tf.argsort(self.past_stage1_interm_scores)[-NUM_INTERM:]
            eps_level = self.LMD2 * (1 - self.epoch_int / self.total_epochs)
            logging.info(f'eps_level: {eps_level}')
            stage1_interm_agg_rates = []
            for i in best_indices:
                raw_agg_rates = self.past_stage1_interm_agg_rates[i].numpy()
                perturbation = np.random.dirichlet(np.ones(NUM_SITES)).astype(np.float32)
                agg_rates = raw_agg_rates + eps_level * perturbation
                agg_rates = np.clip(agg_rates, 0, 1)
                agg_rates /= agg_rates.sum()
                stage1_interm_agg_rates.append(agg_rates)
                logging.info(f'{raw_agg_rates} -> {agg_rates}')

        for i_agg, agg_rates in enumerate(stage1_interm_agg_rates):
            self.stage1_interm_agg_rates[i_agg].assign(agg_rates)
            logging.info(f'Aggregate interim model {i_agg} with {np.asarray(agg_rates)}.')

        # Set aggregated model params
        for model_vars, agg_rates in zip(self.stage1_interm_model_vars[:NUM_INTERM], self.stage1_interm_agg_rates, strict=True):
            assign_aggregate_models(model_vars, self.sitewise_model_vars, agg_rates)

    def stage2_aggregate_model(self):
        sitewise_stage2_agg_rates = []
        for i_site, site in enumerate(self.SITE_NAMES):
            logging.info(f'Agg & personalization for {i_site} {site}.')

            # put local model to the last
            batch_assign_variables(self.stage1_interm_model_vars[-1], self.sitewise_model_vars[i_site])

            # stage2 personalized agg
            self.meta_train_epoch(i_site)
            self.set_agg_vals(mode='assign', i_site=i_site)

            sitewise_stage2_agg_rates.append(self._get_stage2_agg_rates())
        return sitewise_stage2_agg_rates

    def meta_train_epoch(self, i_site):
        ''' Train agg rates by combining `per_var + rate * delta`
        '''
        meta_train_step = self.meta_train_step
        data_iter = self.mode_2_data_iter[META][f'meta_{i_site}']

        self._reset_meta_optim()
        for _ in self.iter_steps(self.mode_2_steps[META]):
            meta_train_step(next(data_iter))

    @tf.function
    def meta_train_step(self, examples):
        LMD1 = self.LMD1

        metrics = {}
        images, labels = examples['image'], examples['label']
        agg_var = self.stage2_one_agg_var
        var_list = [agg_var]
        optimizer = self.meta_optimizer
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(var_list)
            self.set_agg_vals(mode='replace')
            logits = self.model(images, training=False)
            self.set_src_vars()
            seg_loss = self.handle_seg_loss(labels, logits, metrics=metrics)
            reg_loss = tf.nn.l2_loss(self._get_stage2_agg_rates()[-1])
            loss = seg_loss + LMD1 * reg_loss
        self.minimize(
            tape=tape, loss=loss,
            optimizer=optimizer, var_list=var_list,
            weight_decay=0,
        )

    def _reset_meta_optim(self):
        # re-init agg rates
        self.stage2_one_agg_var.assign(tf.zeros([self.NUM_INTERM+1]))
        # re-init meta optim every round, including `iterations`
        for var in self.meta_optimizer_vars:
            var.assign(tf.zeros_like(var))

    def _get_stage2_agg_rates(self):
        var = self.stage2_one_agg_var
        return var - tf.reduce_mean(var) + 1/(self.NUM_INTERM+1)

    def set_agg_vals(self, mode, i_site=None):
        '''
        replace `model`,
        assign `per_model_vars`
        '''
        rates = self._get_stage2_agg_rates()
        new_vals = aggregate_models(self.stage1_interm_model_vars, rates)

        if mode == 'replace':
            set_model_with_values(list(self.ref_2_entry.values()), new_vals, mode='replace')
        else:
            assert mode == 'assign'
            batch_assign_variables(self.sitewise_per_model_vars[i_site], new_vals)

    def set_src_vars(self):
        set_model_with_src_variables(self.ref_2_entry)
