import tensorflow as tf

from . import FedAvg, FederatedAttack


class Median(FedAvg, FederatedAttack):
    @tf.function
    def aggregate_model(self):
        for model_vars in zip(self.global_model_vars, *self.sitewise_model_vars, strict=True):
            global_model_var, sitewise_model_var = model_vars[0], model_vars[1:]
            global_model_var.assign(tf.keras.ops.median(tf.stack(sitewise_model_var), axis=0))
