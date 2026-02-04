from typing import Sequence

import tensorflow as tf

__all__ = [
    'LabelFlip',
    'LabelDilate',
]


class Transform:
    def __init__(self, random=False, batch=None, name=None):
        self.random = random
        self._batch = batch
        self.name = name

    @property
    def batch(self):
        return self._batch

    @batch.setter
    def batch(self, new_batch):
        if self._batch is None:
            self._batch = new_batch
        elif new_batch != self._batch:
            raise ValueError(f'Attempting to turn `{self}.batch=={self._batch}` to `{new_batch}`')

    def __call__(self, dataset: tf.data.Dataset) -> tf.data.Dataset:
        return self.call(dataset)

    def call(self, dataset: tf.data.Dataset) -> tf.data.Dataset:
        raise NotImplementedError

    def get_config(self):
        return {
            'random': self.random,
            'batch': self.batch,
            'name': self.name,
        }


class Map(Transform):
    def __init__(self, keys: str | Sequence[str], parallel=True, **kwargs):
        super().__init__(**kwargs)
        self.keys = convert_to_tuple(keys)
        self.parallel = parallel

    def call(self, dataset: tf.data.Dataset):
        return dataset.map(
            self.map_func,
            num_parallel_calls=tf.data.AUTOTUNE if self.parallel else None,
        )

    def map_func(self, example):
        raise NotImplementedError

    def get_config(self):
        return {
            **super().get_config(),
            'parallel': self.parallel,
            'keys': self.keys,
        }


class LabelFlip(Map):
    def __init__(
        self,
        data_name,
        **kwargs
    ):
        super().__init__(parallel=False, **kwargs)
        self.data_name = data_name

    def map_func(self, example):
        if self.data_name == 'odc':
            keys = self.keys
            key_0, key_1 = keys
            example[key_0], example[key_1] = example[key_1], example[key_0]
        else:
            label = example['label']
            label = 1 - label
            example['label'] = label
        return example


class LabelDilate(Map):
    def __init__(
        self,
        dilation,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.dilation = dilation

    def map_func(self, example):
        dilation = self.dilation
        example['label/origin'] = example['label/origin'] - dilation
        for key in self.keys:
            label = example[key]
            src_dtype = label.dtype
            src_shape = tf.shape(label)[:2]
            dst_shape = src_shape + 2 * dilation
            label = tf.cast(label, tf.float32)
            label = zoom(label, tf.cast(src_shape, tf.float32) / tf.cast(dst_shape, tf.float32))
            label = label > 0.5
            example[key] = tf.cast(label, src_dtype)

        return example

    def get_config(self):
        return {
            **super().get_config(),
            'dilation': self.dilation,
        }
