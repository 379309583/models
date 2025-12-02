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

"""Crowd Analysis Task Definition.

This module defines the training task for crowd analysis, including:
- Model building
- Loss computation
- Metrics tracking
- Training and evaluation steps
"""

from typing import Any, Dict, List, Mapping, Optional, Tuple

from absl import logging
import tensorflow as tf

from official.common import dataset_fn
from official.core import base_task
from official.core import task_factory
from official.vision import keras_cv
from official.vision.beta.dataloaders import input_reader_factory
from official.vision.beta.evaluation import coco_evaluator
from official.vision.beta.projects.crowd_analysis.configs import crowd_analysis as exp_cfg
from official.vision.beta.projects.crowd_analysis.dataloaders import crowd_analysis_input
from official.vision.beta.projects.crowd_analysis.modeling import crowd_analysis_model


@task_factory.register_task_cls(exp_cfg.CrowdAnalysisTask)
class CrowdAnalysisTask(base_task.Task):
  """Crowd analysis task for multi-task learning.

  This task handles training and evaluation of the crowd analysis model,
  which performs person detection along with attribute prediction
  (age, gender, behavior, distance).
  """

  def build_model(self) -> tf.keras.Model:
    """Build the crowd analysis model.

    Returns:
      CrowdAnalysisModel instance.
    """
    input_specs = tf.keras.layers.InputSpec(
        shape=[None] + self.task_config.model.input_size)

    l2_weight_decay = self.task_config.losses.detection.l2_weight_decay
    l2_regularizer = (
        tf.keras.regularizers.l2(l2_weight_decay / 2.0)
        if l2_weight_decay else None)

    model = crowd_analysis_model.build_crowd_analysis_model(
        input_specs=input_specs,
        model_config=self.task_config.model,
        l2_regularizer=l2_regularizer)

    return model

  def initialize(self, model: tf.keras.Model):
    """Initialize model from pretrained checkpoint.

    Args:
      model: The model to initialize.
    """
    if not self.task_config.init_checkpoint:
      return

    ckpt_dir_or_file = self.task_config.init_checkpoint
    if tf.io.gfile.isdir(ckpt_dir_or_file):
      ckpt_dir_or_file = tf.train.latest_checkpoint(ckpt_dir_or_file)

    # Restore checkpoint based on configuration
    if self.task_config.init_checkpoint_modules == 'all':
      ckpt = tf.train.Checkpoint(**model.checkpoint_items)
      status = ckpt.restore(ckpt_dir_or_file)
      status.assert_consumed()
    elif self.task_config.init_checkpoint_modules == 'backbone':
      ckpt = tf.train.Checkpoint(backbone=model.backbone)
      status = ckpt.restore(ckpt_dir_or_file)
      status.expect_partial().assert_existing_objects_matched()
    elif self.task_config.init_checkpoint_modules == 'detection':
      ckpt = tf.train.Checkpoint(
          backbone=model.backbone,
          decoder=model.decoder,
          detection_head=model.detection_head)
      status = ckpt.restore(ckpt_dir_or_file)
      status.expect_partial().assert_existing_objects_matched()
    else:
      raise ValueError(
          f"Unknown init_checkpoint_modules: "
          f"{self.task_config.init_checkpoint_modules}")

    logging.info('Finished loading pretrained checkpoint from %s',
                 ckpt_dir_or_file)

  def build_inputs(
      self,
      params,
      input_context: Optional[tf.distribute.InputContext] = None
  ) -> tf.data.Dataset:
    """Build input dataset.

    Args:
      params: Data configuration parameters.
      input_context: Distribution input context.

    Returns:
      tf.data.Dataset for training or evaluation.
    """
    decoder = crowd_analysis_input.CrowdAnalysisDecoder(
        regenerate_source_id=params.decoder.simple_decoder.regenerate_source_id)

    parser = crowd_analysis_input.CrowdAnalysisParser(
        output_size=self.task_config.model.input_size[:2],
        min_level=self.task_config.model.min_level,
        max_level=self.task_config.model.max_level,
        num_scales=self.task_config.model.anchor.num_scales,
        aspect_ratios=self.task_config.model.anchor.aspect_ratios,
        anchor_size=self.task_config.model.anchor.anchor_size,
        num_age_groups=self.task_config.model.age_head.num_age_groups,
        num_genders=self.task_config.model.gender_head.num_classes,
        num_behaviors=self.task_config.model.behavior_head.num_behaviors,
        max_num_instances=params.parser.max_num_instances,
        match_threshold=params.parser.match_threshold,
        unmatched_threshold=params.parser.unmatched_threshold,
        aug_rand_hflip=params.parser.aug_rand_hflip,
        aug_scale_min=params.parser.aug_scale_min,
        aug_scale_max=params.parser.aug_scale_max,
        aug_rand_brightness=params.parser.aug_rand_brightness,
        aug_rand_contrast=params.parser.aug_rand_contrast,
        aug_rand_saturation=params.parser.aug_rand_saturation,
        skip_crowd_during_training=params.parser.skip_crowd_during_training,
        dtype=params.dtype)

    reader = input_reader_factory.input_reader_generator(
        params,
        dataset_fn=dataset_fn.pick_dataset_fn(params.file_type),
        decoder_fn=decoder.decode,
        parser_fn=parser.parse_fn(params.is_training))

    dataset = reader.read(input_context=input_context)
    return dataset

  def build_losses(
      self,
      outputs: Dict[str, Any],
      labels: Dict[str, tf.Tensor],
      aux_losses: Optional[List[tf.Tensor]] = None
  ) -> Dict[str, tf.Tensor]:
    """Compute all losses for crowd analysis.

    Args:
      outputs: Model outputs dictionary.
      labels: Ground truth labels dictionary.
      aux_losses: Auxiliary losses (e.g., regularization).

    Returns:
      Dictionary of loss tensors.
    """
    losses = {}
    params = self.task_config

    # Detection losses
    detection_losses = self._compute_detection_losses(outputs, labels)
    losses.update(detection_losses)

    # Attribute losses (only if ground truth is available)
    attribute_losses = self._compute_attribute_losses(outputs, labels)
    losses.update(attribute_losses)

    # Total loss
    total_loss = (
        losses['detection_loss'] +
        params.losses.attributes.age_loss_weight * losses.get('age_loss', 0.0) +
        params.losses.attributes.gender_loss_weight * losses.get('gender_loss', 0.0) +
        params.losses.attributes.behavior_loss_weight * losses.get('behavior_loss', 0.0) +
        params.losses.attributes.distance_loss_weight * losses.get('distance_loss', 0.0))

    # Add auxiliary losses (regularization)
    if aux_losses:
      reg_loss = tf.reduce_sum(aux_losses)
      total_loss += reg_loss
      losses['reg_loss'] = reg_loss

    losses['total_loss'] = total_loss
    return losses

  def _compute_detection_losses(
      self,
      outputs: Dict[str, Any],
      labels: Dict[str, tf.Tensor]
  ) -> Dict[str, tf.Tensor]:
    """Compute detection losses (classification + box regression).

    Args:
      outputs: Model outputs.
      labels: Ground truth labels.

    Returns:
      Dictionary with 'cls_loss', 'box_loss', 'detection_loss'.
    """
    params = self.task_config

    # Classification loss (focal loss)
    cls_loss_fn = keras_cv.losses.FocalLoss(
        alpha=params.losses.detection.focal_loss_alpha,
        gamma=params.losses.detection.focal_loss_gamma,
        reduction=tf.keras.losses.Reduction.SUM)

    # Box regression loss (Huber loss)
    box_loss_fn = tf.keras.losses.Huber(
        params.losses.detection.huber_loss_delta,
        reduction=tf.keras.losses.Reduction.SUM)

    # Get sample weights for normalization
    cls_sample_weight = labels['cls_weights']
    box_sample_weight = labels['box_weights']
    num_positives = tf.reduce_sum(box_sample_weight) + 1.0
    cls_sample_weight = cls_sample_weight / num_positives
    box_sample_weight = box_sample_weight / num_positives

    # Flatten multi-level outputs
    y_true_cls = keras_cv.losses.multi_level_flatten(
        labels['cls_targets'], last_dim=None)
    y_true_cls = tf.one_hot(y_true_cls, params.model.num_classes)
    y_pred_cls = keras_cv.losses.multi_level_flatten(
        outputs['cls_outputs'], last_dim=params.model.num_classes)

    y_true_box = keras_cv.losses.multi_level_flatten(
        labels['box_targets'], last_dim=4)
    y_pred_box = keras_cv.losses.multi_level_flatten(
        outputs['box_outputs'], last_dim=4)

    # Compute losses
    cls_loss = cls_loss_fn(
        y_true=y_true_cls, y_pred=y_pred_cls, sample_weight=cls_sample_weight)
    box_loss = box_loss_fn(
        y_true=y_true_box, y_pred=y_pred_box, sample_weight=box_sample_weight)

    detection_loss = cls_loss + params.losses.detection.box_loss_weight * box_loss

    return {
        'cls_loss': cls_loss,
        'box_loss': box_loss,
        'detection_loss': detection_loss,
    }

  def _compute_attribute_losses(
      self,
      outputs: Dict[str, Any],
      labels: Dict[str, tf.Tensor]
  ) -> Dict[str, tf.Tensor]:
    """Compute attribute prediction losses.

    Args:
      outputs: Model outputs.
      labels: Ground truth labels.

    Returns:
      Dictionary with 'age_loss', 'gender_loss', 'behavior_loss', 'distance_loss'.
    """
    losses = {}
    params = self.task_config
    num_instances = labels['num_instances']
    label_smoothing = params.losses.attributes.label_smoothing

    # Create mask for valid instances
    max_instances = tf.shape(labels['ages'])[1]
    instance_mask = tf.sequence_mask(num_instances, maxlen=max_instances)
    instance_mask = tf.cast(instance_mask, tf.float32)

    # Age loss
    if 'age_outputs' in outputs:
      ages = labels['ages']  # [batch, max_instances]
      age_outputs = outputs['age_outputs']  # [batch, max_instances, num_groups]

      if params.model.age_head.predict_exact_age:
        # Regression loss for exact age
        age_loss_fn = tf.keras.losses.MeanSquaredError(
            reduction=tf.keras.losses.Reduction.NONE)
        age_loss = age_loss_fn(
            tf.cast(ages, tf.float32),
            tf.squeeze(age_outputs, -1))
      else:
        # Classification loss for age groups
        age_loss_fn = tf.keras.losses.CategoricalCrossentropy(
            from_logits=False,
            label_smoothing=label_smoothing,
            reduction=tf.keras.losses.Reduction.NONE)
        ages_one_hot = tf.one_hot(ages, params.model.age_head.num_age_groups)
        age_loss = age_loss_fn(ages_one_hot, age_outputs)

      # Apply instance mask and normalize
      age_loss = tf.reduce_sum(age_loss * instance_mask) / (
          tf.reduce_sum(instance_mask) + 1e-6)
      losses['age_loss'] = age_loss

    # Gender loss
    if 'gender_outputs' in outputs:
      genders = labels['genders']  # [batch, max_instances]
      gender_outputs = outputs['gender_outputs']  # [batch, max_instances, 2]

      gender_loss_fn = tf.keras.losses.CategoricalCrossentropy(
          from_logits=False,
          label_smoothing=label_smoothing,
          reduction=tf.keras.losses.Reduction.NONE)
      genders_one_hot = tf.one_hot(genders, params.model.gender_head.num_classes)
      gender_loss = gender_loss_fn(genders_one_hot, gender_outputs)

      gender_loss = tf.reduce_sum(gender_loss * instance_mask) / (
          tf.reduce_sum(instance_mask) + 1e-6)
      losses['gender_loss'] = gender_loss

    # Behavior loss
    if 'behavior_outputs' in outputs:
      behaviors = labels['behaviors']  # [batch, max_instances] or multi-hot
      behavior_outputs = outputs['behavior_outputs']  # [batch, max_instances, num_behaviors]

      if params.model.behavior_head.multi_label:
        # Multi-label binary cross entropy
        behavior_loss_fn = tf.keras.losses.BinaryCrossentropy(
            from_logits=False,
            label_smoothing=label_smoothing,
            reduction=tf.keras.losses.Reduction.NONE)
        # Assume behaviors is multi-hot encoded
        behavior_loss = behavior_loss_fn(
            tf.cast(behaviors, tf.float32), behavior_outputs)
        behavior_loss = tf.reduce_mean(behavior_loss, axis=-1)
      else:
        # Single-label cross entropy
        behavior_loss_fn = tf.keras.losses.CategoricalCrossentropy(
            from_logits=False,
            label_smoothing=label_smoothing,
            reduction=tf.keras.losses.Reduction.NONE)
        behaviors_one_hot = tf.one_hot(
            behaviors, params.model.behavior_head.num_behaviors)
        behavior_loss = behavior_loss_fn(behaviors_one_hot, behavior_outputs)

      behavior_loss = tf.reduce_sum(behavior_loss * instance_mask) / (
          tf.reduce_sum(instance_mask) + 1e-6)
      losses['behavior_loss'] = behavior_loss

    # Distance loss (if ground truth distance matrix is available)
    if 'distance_outputs' in outputs and 'distance_matrix' in labels:
      gt_distances = labels['distance_matrix']
      pred_distances = outputs['distance_outputs']['distance_matrix']

      distance_loss_fn = tf.keras.losses.MeanAbsoluteError(
          reduction=tf.keras.losses.Reduction.NONE)
      distance_loss = distance_loss_fn(gt_distances, pred_distances)
      distance_loss = tf.reduce_mean(distance_loss)
      losses['distance_loss'] = distance_loss
    else:
      losses['distance_loss'] = tf.constant(0.0)

    return losses

  def build_metrics(self, training: bool = True) -> List[tf.keras.metrics.Metric]:
    """Build metrics for tracking.

    Args:
      training: Whether building metrics for training.

    Returns:
      List of metric objects.
    """
    metrics = []

    # Loss metrics
    metric_names = [
        'total_loss', 'detection_loss', 'cls_loss', 'box_loss',
        'age_loss', 'gender_loss', 'behavior_loss', 'distance_loss'
    ]
    for name in metric_names:
      metrics.append(tf.keras.metrics.Mean(name, dtype=tf.float32))

    if not training:
      # Evaluation metrics
      if self.task_config.eval_detection:
        self.coco_metric = coco_evaluator.COCOEvaluator(
            annotation_file=self.task_config.annotation_file,
            include_mask=False,
            per_category_metrics=self.task_config.per_category_metrics)

      if self.task_config.eval_age:
        metrics.append(tf.keras.metrics.CategoricalAccuracy(
            name='age_accuracy', dtype=tf.float32))

      if self.task_config.eval_gender:
        metrics.append(tf.keras.metrics.CategoricalAccuracy(
            name='gender_accuracy', dtype=tf.float32))

      if self.task_config.eval_behavior:
        metrics.append(tf.keras.metrics.BinaryAccuracy(
            name='behavior_accuracy', dtype=tf.float32))

    return metrics

  def train_step(
      self,
      inputs: Tuple[Dict[str, tf.Tensor], Dict[str, tf.Tensor]],
      model: tf.keras.Model,
      optimizer: tf.keras.optimizers.Optimizer,
      metrics: Optional[List[tf.keras.metrics.Metric]] = None
  ) -> Dict[str, tf.Tensor]:
    """Perform one training step.

    Args:
      inputs: Tuple of (features, labels).
      model: The model to train.
      optimizer: The optimizer.
      metrics: List of metrics to update.

    Returns:
      Dictionary of loss values.
    """
    features, labels = inputs

    with tf.GradientTape() as tape:
      outputs = model(
          features['image'],
          anchor_boxes=features['anchor_boxes'],
          training=True)

      # Add attribute outputs for training
      # Extract ROI features using ground truth boxes
      if hasattr(model, '_extract_roi_features'):
        boxes = labels['boxes']
        backbone_features = model.backbone(features['image'], training=True)
        decoder_features = model.decoder(backbone_features, training=True)
        roi_features = model._extract_roi_features(decoder_features, boxes)

        # Get attribute predictions
        if model._age_head is not None:
          outputs['age_outputs'] = model._age_head(roi_features, training=True)
        if model._gender_head is not None:
          outputs['gender_outputs'] = model._gender_head(roi_features, training=True)
        if model._behavior_head is not None:
          outputs['behavior_outputs'] = model._behavior_head(roi_features, training=True)
        if model._distance_head is not None:
          outputs['distance_outputs'] = model._distance_head(
              roi_features, boxes=boxes, training=True)

      losses = self.build_losses(
          outputs=outputs,
          labels=labels,
          aux_losses=model.losses)

      # Scale loss for mixed precision
      scaled_loss = losses['total_loss']
      if isinstance(optimizer, tf.keras.mixed_precision.LossScaleOptimizer):
        scaled_loss = optimizer.get_scaled_loss(scaled_loss)

    # Compute and apply gradients
    gradients = tape.gradient(scaled_loss, model.trainable_variables)
    if isinstance(optimizer, tf.keras.mixed_precision.LossScaleOptimizer):
      gradients = optimizer.get_unscaled_gradients(gradients)

    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    # Update metrics
    if metrics:
      for metric in metrics:
        if metric.name in losses:
          metric.update_state(losses[metric.name])

    return losses

  def validation_step(
      self,
      inputs: Tuple[Dict[str, tf.Tensor], Dict[str, tf.Tensor]],
      model: tf.keras.Model,
      metrics: Optional[List[tf.keras.metrics.Metric]] = None
  ) -> Dict[str, tf.Tensor]:
    """Perform one validation step.

    Args:
      inputs: Tuple of (features, labels).
      model: The model to evaluate.
      metrics: List of metrics to update.

    Returns:
      Dictionary of outputs and metrics.
    """
    features, labels = inputs

    outputs = model(
        features['image'],
        image_shape=features['image_info'][:, :2],
        anchor_boxes=features['anchor_boxes'],
        training=False)

    # Compute losses
    losses = self.build_losses(outputs=outputs, labels=labels)

    # Update loss metrics
    if metrics:
      for metric in metrics:
        if metric.name in losses:
          metric.update_state(losses[metric.name])

    # Update detection metrics
    if self.task_config.eval_detection and hasattr(self, 'coco_metric'):
      detection_outputs = {
          'source_id': features['source_id'],
          'detection_boxes': outputs['detections']['detection_boxes'],
          'detection_scores': outputs['detections']['detection_scores'],
          'detection_classes': outputs['detections']['detection_classes'],
          'num_detections': outputs['detections']['num_detections'],
          'image_info': features['image_info'],
      }
      self.coco_metric.update_state(labels, detection_outputs)

    return outputs

  def aggregate_logs(
      self,
      state: Optional[Dict[str, Any]] = None,
      step_outputs: Optional[Dict[str, Any]] = None
  ) -> Dict[str, Any]:
    """Aggregate evaluation logs.

    Args:
      state: Current aggregation state.
      step_outputs: Outputs from the current step.

    Returns:
      Updated aggregation state.
    """
    if state is None:
      state = {}

    if hasattr(self, 'coco_metric'):
      state['coco_metrics'] = self.coco_metric.result()

    return state

  def reduce_aggregated_logs(
      self,
      aggregated_logs: Dict[str, Any],
      global_step: Optional[tf.Tensor] = None
  ) -> Dict[str, Any]:
    """Reduce aggregated logs across workers.

    Args:
      aggregated_logs: Aggregated logs from all workers.
      global_step: Current global step.

    Returns:
      Reduced logs.
    """
    if hasattr(self, 'coco_metric'):
      self.coco_metric.reset_states()

    return aggregated_logs
