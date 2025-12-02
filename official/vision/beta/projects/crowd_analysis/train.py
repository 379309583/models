# Copyright 2024 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Training script for crowd analysis model.

This script provides the entry point for training and evaluating
crowd analysis models for urban space vision analysis.

Usage:
  python train.py \
    --experiment=crowd_analysis_resnet50_fpn \
    --config_file=path/to/config.yaml \
    --mode=train_and_eval \
    --model_dir=/tmp/crowd_analysis

Example configuration (YAML):
  task:
    model:
      input_size: [640, 640, 3]
      backbone:
        type: resnet
        resnet:
          model_id: 50
    train_data:
      input_path: /path/to/train*.tfrecord
      global_batch_size: 32
    validation_data:
      input_path: /path/to/val*.tfrecord
      global_batch_size: 8
  trainer:
    train_steps: 100000
    validation_interval: 1000
    checkpoint_interval: 1000
    optimizer_config:
      learning_rate:
        type: cosine
        cosine:
          initial_learning_rate: 0.01
          decay_steps: 100000
      warmup:
        type: linear
        linear:
          warmup_steps: 1000
"""

from absl import app
from absl import flags
from absl import logging
import gin
import tensorflow as tf

from official.common import distribute_utils
from official.common import flags as tfm_flags
from official.core import task_factory
from official.core import train_lib
from official.core import train_utils
from official.modeling import performance

# Import to register configs and tasks
from official.vision.beta.projects.crowd_analysis.common import registry_imports  # pylint: disable=unused-import

FLAGS = flags.FLAGS


def main(_):
  """Main training entry point."""
  gin.parse_config_files_and_bindings(FLAGS.gin_file, FLAGS.gin_params)

  params = train_utils.parse_configuration(FLAGS)

  # Set up distribution strategy
  distribution_strategy = distribute_utils.get_distribution_strategy(
      distribution_strategy=params.runtime.distribution_strategy,
      all_reduce_alg=params.runtime.all_reduce_alg,
      num_gpus=params.runtime.num_gpus,
      tpu_address=params.runtime.tpu)

  with distribution_strategy.scope():
    # Build and compile task
    task = task_factory.get_task(params.task, logging_dir=FLAGS.model_dir)

    # Enable mixed precision if configured
    if params.runtime.mixed_precision_dtype:
      performance.set_mixed_precision_policy(params.runtime.mixed_precision_dtype)

    # Run training/evaluation
    train_lib.run_experiment(
        distribution_strategy=distribution_strategy,
        task=task,
        mode=FLAGS.mode,
        params=params,
        model_dir=FLAGS.model_dir)


if __name__ == '__main__':
  tfm_flags.define_flags()
  app.run(main)
