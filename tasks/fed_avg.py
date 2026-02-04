import tensorflow as tf
from absl import logging

from utils import assign_aggregate_models, batch_assign_variables, clone_variables, variable_hits

from . import Federated


class FedAvg(Federated):
    def build_model(self):
        super().build_model()
        self.global_model_vars = clone_variables(self.one_model_vars, '_glob')

    def run_train_core(self):
        ''' Sit-wise local train with sync and agg.
        '''
        AGG_FREQ = self.AGG_FREQ

        if (AGG_FREQ < 0) and (self.epoch % AGG_FREQ == 0):
            logging.info('Sync triggered.')
            self.sync_models()

        log, _ = super().run_train_core()

        if (AGG_FREQ < 0) and (self.epoch % AGG_FREQ == 0):
            logging.info('Agg triggered.')
            self.aggregate_model()

        return log, {}

    @tf.function
    def sync_models(self):
        ''' Synchronize `self.global_model_vars` -> `self.sitewise_model_vars`
        '''
        assert not self.FT_INCLUDE
        AGG_EXCLUDE = self.AGG_EXCLUDE

        for global_model_var, *sitewise_model_var in zip(
            self.global_model_vars, *self.sitewise_model_vars, strict=True
        ):
            if AGG_EXCLUDE and variable_hits(global_model_var.name, AGG_EXCLUDE):
                continue
            for var in sitewise_model_var:
                var.assign(global_model_var)

    @tf.function
    def aggregate_model(self):
        ''' Aggregate `self.sitewise_model_vars` -> self.global_model_vars
        '''
        assert not self.FT_INCLUDE
        AGG_EXCLUDE = self.AGG_EXCLUDE

        sitewise_agg_rate = self.get_agg_rates()

        assign_aggregate_models(
            self.global_model_vars,
            self.sitewise_model_vars,
            sitewise_agg_rate,
            exclude=AGG_EXCLUDE,
        )

    def run_test_core(self):
        ''' Test global model.
        '''
        sitewise_log = []

        batch_assign_variables(self.one_model_vars, self.global_model_vars)

        for i_site, site in enumerate(self.SITE_NAMES):
            logging.info(f'Testing site {site}.')

            self.reset_metrics()
            self.test_epoch(i_site)

            sitewise_log.append(self.get_log())

        return self.handle_sitewise_log(sitewise_log), {}
