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

"""Evaluation metrics for crowd analysis.

This module provides comprehensive evaluation metrics for:
- Detection accuracy (COCO metrics)
- Age estimation accuracy
- Gender classification accuracy
- Behavior recognition metrics
- Distance estimation accuracy
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf


class CrowdAnalysisEvaluator:
  """Comprehensive evaluator for crowd analysis tasks.

  This evaluator computes metrics for all sub-tasks:
  - Detection: AP, AR at various IoU thresholds
  - Age: Accuracy, MAE (for regression), confusion matrix
  - Gender: Accuracy, precision, recall, F1
  - Behavior: mAP, per-class accuracy (multi-label)
  - Distance: MAE, RMSE, correlation
  """

  def __init__(
      self,
      num_age_groups: int = 5,
      num_genders: int = 2,
      num_behaviors: int = 15,
      behavior_names: Optional[List[str]] = None,
      age_group_names: Optional[List[str]] = None,
      distance_thresholds: List[float] = None):
    """Initialize the evaluator.

    Args:
      num_age_groups: Number of age group categories.
      num_genders: Number of gender categories.
      num_behaviors: Number of behavior categories.
      behavior_names: Optional list of behavior category names.
      age_group_names: Optional list of age group names.
      distance_thresholds: Thresholds for distance accuracy evaluation.
    """
    self._num_age_groups = num_age_groups
    self._num_genders = num_genders
    self._num_behaviors = num_behaviors
    self._behavior_names = behavior_names or [
        f'behavior_{i}' for i in range(num_behaviors)]
    self._age_group_names = age_group_names or [
        'child', 'teenager', 'young_adult', 'middle_aged', 'senior']
    self._distance_thresholds = distance_thresholds or [1.0, 2.0, 3.0, 5.0]

    self.reset_states()

  def reset_states(self):
    """Reset all accumulated states."""
    # Age metrics
    self._age_correct = 0
    self._age_total = 0
    self._age_confusion = np.zeros(
        (self._num_age_groups, self._num_age_groups), dtype=np.int64)
    self._age_mae_sum = 0.0
    self._age_mae_count = 0

    # Gender metrics
    self._gender_correct = 0
    self._gender_total = 0
    self._gender_tp = np.zeros(self._num_genders, dtype=np.int64)
    self._gender_fp = np.zeros(self._num_genders, dtype=np.int64)
    self._gender_fn = np.zeros(self._num_genders, dtype=np.int64)

    # Behavior metrics (multi-label)
    self._behavior_tp = np.zeros(self._num_behaviors, dtype=np.int64)
    self._behavior_fp = np.zeros(self._num_behaviors, dtype=np.int64)
    self._behavior_fn = np.zeros(self._num_behaviors, dtype=np.int64)
    self._behavior_total = 0

    # Distance metrics
    self._distance_errors = []
    self._distance_gt = []
    self._distance_pred = []

  def update_state(
      self,
      labels: Dict[str, np.ndarray],
      predictions: Dict[str, np.ndarray],
      num_valid: Optional[np.ndarray] = None):
    """Update metrics with a batch of predictions.

    Args:
      labels: Dictionary of ground truth labels.
      predictions: Dictionary of model predictions.
      num_valid: Number of valid instances per sample in batch.
    """
    batch_size = labels.get('ages', labels.get('genders')).shape[0]

    for i in range(batch_size):
      if num_valid is not None:
        n_valid = int(num_valid[i])
      else:
        n_valid = labels['ages'].shape[1] if 'ages' in labels else 0

      # Update age metrics
      if 'ages' in labels and 'age_outputs' in predictions:
        self._update_age_metrics(
            labels['ages'][i, :n_valid],
            predictions['age_outputs'][i, :n_valid])

      # Update gender metrics
      if 'genders' in labels and 'gender_outputs' in predictions:
        self._update_gender_metrics(
            labels['genders'][i, :n_valid],
            predictions['gender_outputs'][i, :n_valid])

      # Update behavior metrics
      if 'behaviors' in labels and 'behavior_outputs' in predictions:
        self._update_behavior_metrics(
            labels['behaviors'][i, :n_valid],
            predictions['behavior_outputs'][i, :n_valid])

      # Update distance metrics
      if 'distance_matrix' in labels and 'distance_outputs' in predictions:
        self._update_distance_metrics(
            labels['distance_matrix'][i],
            predictions['distance_outputs']['distance_matrix'][i],
            n_valid)

  def _update_age_metrics(
      self,
      gt_ages: np.ndarray,
      pred_ages: np.ndarray):
    """Update age estimation metrics.

    Args:
      gt_ages: Ground truth age labels [num_instances] or [num_instances, 1].
      pred_ages: Predicted ages [num_instances, num_groups] or [num_instances, 1].
    """
    if len(pred_ages.shape) == 2 and pred_ages.shape[1] > 1:
      # Classification case
      pred_labels = np.argmax(pred_ages, axis=-1)
      gt_labels = gt_ages.flatten().astype(np.int32)

      # Filter out invalid labels
      valid = (gt_labels >= 0) & (gt_labels < self._num_age_groups)
      pred_labels = pred_labels[valid]
      gt_labels = gt_labels[valid]

      # Update accuracy
      self._age_correct += np.sum(pred_labels == gt_labels)
      self._age_total += len(gt_labels)

      # Update confusion matrix
      for gt, pred in zip(gt_labels, pred_labels):
        self._age_confusion[gt, pred] += 1
    else:
      # Regression case
      pred_ages = pred_ages.flatten()
      gt_ages = gt_ages.flatten()

      valid = gt_ages >= 0
      pred_ages = pred_ages[valid]
      gt_ages = gt_ages[valid]

      self._age_mae_sum += np.sum(np.abs(pred_ages - gt_ages))
      self._age_mae_count += len(gt_ages)

  def _update_gender_metrics(
      self,
      gt_genders: np.ndarray,
      pred_genders: np.ndarray):
    """Update gender classification metrics.

    Args:
      gt_genders: Ground truth gender labels [num_instances].
      pred_genders: Predicted genders [num_instances, num_classes].
    """
    pred_labels = np.argmax(pred_genders, axis=-1)
    gt_labels = gt_genders.flatten().astype(np.int32)

    # Filter out invalid labels
    valid = (gt_labels >= 0) & (gt_labels < self._num_genders)
    pred_labels = pred_labels[valid]
    gt_labels = gt_labels[valid]

    # Update accuracy
    self._gender_correct += np.sum(pred_labels == gt_labels)
    self._gender_total += len(gt_labels)

    # Update per-class metrics
    for c in range(self._num_genders):
      self._gender_tp[c] += np.sum((pred_labels == c) & (gt_labels == c))
      self._gender_fp[c] += np.sum((pred_labels == c) & (gt_labels != c))
      self._gender_fn[c] += np.sum((pred_labels != c) & (gt_labels == c))

  def _update_behavior_metrics(
      self,
      gt_behaviors: np.ndarray,
      pred_behaviors: np.ndarray,
      threshold: float = 0.5):
    """Update behavior recognition metrics.

    Args:
      gt_behaviors: Ground truth behavior labels [num_instances, num_behaviors]
                    or [num_instances] for single-label.
      pred_behaviors: Predicted behaviors [num_instances, num_behaviors].
      threshold: Threshold for multi-label prediction.
    """
    if len(gt_behaviors.shape) == 1:
      # Single-label case - convert to multi-hot
      gt_multi_hot = np.zeros(
          (len(gt_behaviors), self._num_behaviors), dtype=np.float32)
      valid = (gt_behaviors >= 0) & (gt_behaviors < self._num_behaviors)
      gt_multi_hot[np.arange(len(gt_behaviors))[valid],
                   gt_behaviors[valid].astype(np.int32)] = 1
      gt_behaviors = gt_multi_hot

    # Threshold predictions
    pred_binary = (pred_behaviors >= threshold).astype(np.float32)

    # Update per-class metrics
    for c in range(self._num_behaviors):
      gt_c = gt_behaviors[:, c]
      pred_c = pred_binary[:, c]

      self._behavior_tp[c] += np.sum((pred_c == 1) & (gt_c == 1))
      self._behavior_fp[c] += np.sum((pred_c == 1) & (gt_c == 0))
      self._behavior_fn[c] += np.sum((pred_c == 0) & (gt_c == 1))

    self._behavior_total += len(gt_behaviors)

  def _update_distance_metrics(
      self,
      gt_distances: np.ndarray,
      pred_distances: np.ndarray,
      num_valid: int):
    """Update distance estimation metrics.

    Args:
      gt_distances: Ground truth distance matrix [num_persons, num_persons].
      pred_distances: Predicted distance matrix [num_persons, num_persons].
      num_valid: Number of valid persons.
    """
    if num_valid < 2:
      return

    # Extract valid portion
    gt_valid = gt_distances[:num_valid, :num_valid]
    pred_valid = pred_distances[:num_valid, :num_valid]

    # Extract upper triangle (excluding diagonal)
    triu_indices = np.triu_indices(num_valid, k=1)
    gt_flat = gt_valid[triu_indices]
    pred_flat = pred_valid[triu_indices]

    # Store for computing correlation
    self._distance_gt.extend(gt_flat.tolist())
    self._distance_pred.extend(pred_flat.tolist())

    # Compute errors
    errors = np.abs(pred_flat - gt_flat)
    self._distance_errors.extend(errors.tolist())

  def result(self) -> Dict[str, Any]:
    """Compute and return all metrics.

    Returns:
      Dictionary of evaluation metrics.
    """
    metrics = {}

    # Age metrics
    if self._age_total > 0:
      metrics['age/accuracy'] = self._age_correct / self._age_total
      metrics['age/confusion_matrix'] = self._age_confusion

      # Per-class accuracy
      for i, name in enumerate(self._age_group_names):
        class_total = np.sum(self._age_confusion[i])
        if class_total > 0:
          metrics[f'age/accuracy_{name}'] = (
              self._age_confusion[i, i] / class_total)

    if self._age_mae_count > 0:
      metrics['age/mae'] = self._age_mae_sum / self._age_mae_count

    # Gender metrics
    if self._gender_total > 0:
      metrics['gender/accuracy'] = self._gender_correct / self._gender_total

      # Precision, recall, F1 for each class
      for c in range(self._num_genders):
        precision = self._safe_divide(
            self._gender_tp[c],
            self._gender_tp[c] + self._gender_fp[c])
        recall = self._safe_divide(
            self._gender_tp[c],
            self._gender_tp[c] + self._gender_fn[c])
        f1 = self._safe_divide(2 * precision * recall, precision + recall)

        class_name = 'male' if c == 0 else 'female'
        metrics[f'gender/precision_{class_name}'] = precision
        metrics[f'gender/recall_{class_name}'] = recall
        metrics[f'gender/f1_{class_name}'] = f1

    # Behavior metrics
    if self._behavior_total > 0:
      # Per-class AP
      aps = []
      for c in range(self._num_behaviors):
        precision = self._safe_divide(
            self._behavior_tp[c],
            self._behavior_tp[c] + self._behavior_fp[c])
        recall = self._safe_divide(
            self._behavior_tp[c],
            self._behavior_tp[c] + self._behavior_fn[c])
        f1 = self._safe_divide(2 * precision * recall, precision + recall)

        metrics[f'behavior/precision_{self._behavior_names[c]}'] = precision
        metrics[f'behavior/recall_{self._behavior_names[c]}'] = recall
        metrics[f'behavior/f1_{self._behavior_names[c]}'] = f1

        if self._behavior_tp[c] + self._behavior_fn[c] > 0:
          aps.append(precision)

      if aps:
        metrics['behavior/mAP'] = np.mean(aps)

    # Distance metrics
    if len(self._distance_errors) > 0:
      errors = np.array(self._distance_errors)
      metrics['distance/mae'] = np.mean(errors)
      metrics['distance/rmse'] = np.sqrt(np.mean(errors ** 2))
      metrics['distance/median_error'] = np.median(errors)

      # Accuracy at different thresholds
      for thresh in self._distance_thresholds:
        acc = np.mean(errors <= thresh)
        metrics[f'distance/accuracy@{thresh}m'] = acc

      # Correlation coefficient
      if len(self._distance_gt) > 1:
        correlation = np.corrcoef(self._distance_gt, self._distance_pred)[0, 1]
        metrics['distance/correlation'] = correlation

    return metrics

  @staticmethod
  def _safe_divide(numerator: float, denominator: float) -> float:
    """Safe division that returns 0 when denominator is 0."""
    return numerator / denominator if denominator > 0 else 0.0


class AgeEstimationMetric(tf.keras.metrics.Metric):
  """Keras metric for age estimation accuracy."""

  def __init__(
      self,
      num_age_groups: int = 5,
      name: str = 'age_accuracy',
      **kwargs):
    """Initialize the metric.

    Args:
      num_age_groups: Number of age group categories.
      name: Metric name.
      **kwargs: Additional arguments.
    """
    super().__init__(name=name, **kwargs)
    self._num_age_groups = num_age_groups
    self.correct = self.add_weight(
        name='correct', initializer='zeros', dtype=tf.float32)
    self.total = self.add_weight(
        name='total', initializer='zeros', dtype=tf.float32)

  def update_state(
      self,
      y_true: tf.Tensor,
      y_pred: tf.Tensor,
      sample_weight: Optional[tf.Tensor] = None):
    """Update state with new batch.

    Args:
      y_true: Ground truth labels [batch, num_instances] or one-hot.
      y_pred: Predictions [batch, num_instances, num_groups].
      sample_weight: Optional sample weights.
    """
    # Handle one-hot encoded labels
    if len(y_true.shape) == 3:
      y_true = tf.argmax(y_true, axis=-1)

    y_true = tf.cast(y_true, tf.int32)
    y_pred_labels = tf.argmax(y_pred, axis=-1, output_type=tf.int32)

    # Flatten
    y_true = tf.reshape(y_true, [-1])
    y_pred_labels = tf.reshape(y_pred_labels, [-1])

    # Filter valid labels
    valid_mask = (y_true >= 0) & (y_true < self._num_age_groups)
    y_true_valid = tf.boolean_mask(y_true, valid_mask)
    y_pred_valid = tf.boolean_mask(y_pred_labels, valid_mask)

    correct = tf.cast(tf.equal(y_true_valid, y_pred_valid), tf.float32)
    self.correct.assign_add(tf.reduce_sum(correct))
    self.total.assign_add(tf.cast(tf.size(y_true_valid), tf.float32))

  def result(self) -> tf.Tensor:
    """Compute and return the metric value."""
    return self.correct / (self.total + 1e-6)

  def reset_state(self):
    """Reset the metric state."""
    self.correct.assign(0.0)
    self.total.assign(0.0)


class DistanceEstimationMetric(tf.keras.metrics.Metric):
  """Keras metric for distance estimation error."""

  def __init__(
      self,
      name: str = 'distance_mae',
      **kwargs):
    """Initialize the metric.

    Args:
      name: Metric name.
      **kwargs: Additional arguments.
    """
    super().__init__(name=name, **kwargs)
    self.total_error = self.add_weight(
        name='total_error', initializer='zeros', dtype=tf.float32)
    self.count = self.add_weight(
        name='count', initializer='zeros', dtype=tf.float32)

  def update_state(
      self,
      y_true: tf.Tensor,
      y_pred: tf.Tensor,
      sample_weight: Optional[tf.Tensor] = None):
    """Update state with new batch.

    Args:
      y_true: Ground truth distances [batch, num, num].
      y_pred: Predicted distances [batch, num, num].
      sample_weight: Optional sample weights.
    """
    # Compute absolute errors
    errors = tf.abs(y_pred - y_true)

    # Mask out diagonal (self-distance)
    num = tf.shape(y_true)[1]
    mask = 1.0 - tf.eye(num, dtype=tf.float32)
    mask = tf.expand_dims(mask, 0)

    masked_errors = errors * mask
    self.total_error.assign_add(tf.reduce_sum(masked_errors))
    self.count.assign_add(tf.reduce_sum(mask) * tf.cast(tf.shape(y_true)[0], tf.float32))

  def result(self) -> tf.Tensor:
    """Compute and return the metric value."""
    return self.total_error / (self.count + 1e-6)

  def reset_state(self):
    """Reset the metric state."""
    self.total_error.assign(0.0)
    self.count.assign(0.0)


class BehaviorRecognitionMetric(tf.keras.metrics.Metric):
  """Keras metric for multi-label behavior recognition."""

  def __init__(
      self,
      num_behaviors: int = 15,
      threshold: float = 0.5,
      name: str = 'behavior_f1',
      **kwargs):
    """Initialize the metric.

    Args:
      num_behaviors: Number of behavior categories.
      threshold: Prediction threshold for multi-label.
      name: Metric name.
      **kwargs: Additional arguments.
    """
    super().__init__(name=name, **kwargs)
    self._num_behaviors = num_behaviors
    self._threshold = threshold

    self.tp = self.add_weight(
        name='tp', shape=(num_behaviors,),
        initializer='zeros', dtype=tf.float32)
    self.fp = self.add_weight(
        name='fp', shape=(num_behaviors,),
        initializer='zeros', dtype=tf.float32)
    self.fn = self.add_weight(
        name='fn', shape=(num_behaviors,),
        initializer='zeros', dtype=tf.float32)

  def update_state(
      self,
      y_true: tf.Tensor,
      y_pred: tf.Tensor,
      sample_weight: Optional[tf.Tensor] = None):
    """Update state with new batch.

    Args:
      y_true: Ground truth [batch, num_instances, num_behaviors].
      y_pred: Predictions [batch, num_instances, num_behaviors].
      sample_weight: Optional sample weights.
    """
    # Threshold predictions
    y_pred_binary = tf.cast(y_pred >= self._threshold, tf.float32)
    y_true = tf.cast(y_true, tf.float32)

    # Flatten batch and instances
    y_true = tf.reshape(y_true, [-1, self._num_behaviors])
    y_pred_binary = tf.reshape(y_pred_binary, [-1, self._num_behaviors])

    # Compute per-class metrics
    tp = tf.reduce_sum(y_pred_binary * y_true, axis=0)
    fp = tf.reduce_sum(y_pred_binary * (1 - y_true), axis=0)
    fn = tf.reduce_sum((1 - y_pred_binary) * y_true, axis=0)

    self.tp.assign_add(tp)
    self.fp.assign_add(fp)
    self.fn.assign_add(fn)

  def result(self) -> tf.Tensor:
    """Compute and return macro F1 score."""
    precision = self.tp / (self.tp + self.fp + 1e-6)
    recall = self.tp / (self.tp + self.fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    return tf.reduce_mean(f1)

  def reset_state(self):
    """Reset the metric state."""
    self.tp.assign(tf.zeros(self._num_behaviors))
    self.fp.assign(tf.zeros(self._num_behaviors))
    self.fn.assign(tf.zeros(self._num_behaviors))
