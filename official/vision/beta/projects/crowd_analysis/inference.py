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

"""Inference utilities for crowd analysis.

This module provides easy-to-use interfaces for running crowd analysis
inference on images and videos.

Usage:
  # Single image inference
  analyzer = CrowdAnalyzer(model_path='/path/to/saved_model')
  results = analyzer.analyze_image('image.jpg')

  # Video inference
  for frame_results in analyzer.analyze_video('video.mp4'):
      print(f"Frame {frame_results['frame_id']}: {frame_results['num_persons']} people")

  # Batch inference
  results = analyzer.analyze_batch(['img1.jpg', 'img2.jpg', 'img3.jpg'])
"""

import os
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf

from official.vision.beta.projects.crowd_analysis.configs import crowd_analysis as cfg
from official.vision.beta.projects.crowd_analysis.ops import distance_ops


# Mapping from class indices to human-readable names
AGE_GROUP_NAMES = ['child', 'teenager', 'young_adult', 'middle_aged', 'senior']
GENDER_NAMES = ['male', 'female']
BEHAVIOR_NAMES = [
    'standing', 'walking', 'running', 'sitting', 'lying_down',
    'talking', 'using_phone', 'carrying_object', 'pushing_cart',
    'cycling', 'gathering', 'queuing', 'crossing_street', 'waiting', 'other'
]


class CrowdAnalyzer:
  """High-level interface for crowd analysis.

  This class provides an easy-to-use interface for running crowd analysis
  on images and videos, including person detection, attribute estimation,
  and distance calculation.
  """

  def __init__(
      self,
      model_path: str,
      input_size: Tuple[int, int] = (640, 640),
      score_threshold: float = 0.5,
      max_detections: int = 200,
      use_gpu: bool = True):
    """Initialize the crowd analyzer.

    Args:
      model_path: Path to saved model directory.
      input_size: Input image size (height, width).
      score_threshold: Detection score threshold.
      max_detections: Maximum number of detections per image.
      use_gpu: Whether to use GPU for inference.
    """
    self._input_size = input_size
    self._score_threshold = score_threshold
    self._max_detections = max_detections

    # Configure GPU usage
    if not use_gpu:
      tf.config.set_visible_devices([], 'GPU')

    # Load model
    self._model = tf.saved_model.load(model_path)

  def preprocess_image(
      self,
      image: Union[str, np.ndarray, tf.Tensor]
  ) -> Tuple[tf.Tensor, Dict[str, Any]]:
    """Preprocess an image for inference.

    Args:
      image: Image path, numpy array, or tensor.

    Returns:
      Tuple of (preprocessed image tensor, image info dict).
    """
    # Load image if path is provided
    if isinstance(image, str):
      image = tf.io.read_file(image)
      image = tf.io.decode_image(image, channels=3)

    image = tf.cast(image, tf.float32)
    original_shape = tf.shape(image)

    # Resize to input size
    image_resized = tf.image.resize(
        image, self._input_size, method='bilinear')

    # Normalize
    image_normalized = image_resized / 255.0
    mean = tf.constant([0.485, 0.456, 0.406])
    std = tf.constant([0.229, 0.224, 0.225])
    image_normalized = (image_normalized - mean) / std

    # Add batch dimension
    image_batch = tf.expand_dims(image_normalized, 0)

    image_info = {
        'original_height': original_shape[0],
        'original_width': original_shape[1],
        'input_height': self._input_size[0],
        'input_width': self._input_size[1],
        'scale_y': tf.cast(self._input_size[0], tf.float32) / tf.cast(original_shape[0], tf.float32),
        'scale_x': tf.cast(self._input_size[1], tf.float32) / tf.cast(original_shape[1], tf.float32),
    }

    return image_batch, image_info

  def postprocess_results(
      self,
      outputs: Dict[str, tf.Tensor],
      image_info: Dict[str, Any]
  ) -> Dict[str, Any]:
    """Postprocess model outputs to human-readable format.

    Args:
      outputs: Raw model outputs.
      image_info: Image information from preprocessing.

    Returns:
      Dictionary of analysis results.
    """
    results = {
        'persons': [],
        'num_persons': 0,
        'distance_matrix': None,
        'density_map': None,
        'statistics': {},
    }

    # Process detections
    if 'detections' in outputs:
      detections = outputs['detections']
      boxes = detections['detection_boxes'][0].numpy()
      scores = detections['detection_scores'][0].numpy()
      num_dets = int(detections['num_detections'][0].numpy())

      # Filter by score threshold
      valid_indices = []
      for i in range(num_dets):
        if scores[i] >= self._score_threshold:
          valid_indices.append(i)

      valid_indices = valid_indices[:self._max_detections]
      results['num_persons'] = len(valid_indices)

      # Get attribute predictions
      age_outputs = outputs.get('age_outputs', [None])[0]
      gender_outputs = outputs.get('gender_outputs', [None])[0]
      behavior_outputs = outputs.get('behavior_outputs', [None])[0]

      # Process each person
      for idx, i in enumerate(valid_indices):
        person = {
            'id': idx,
            'box': self._scale_box_to_original(
                boxes[i], image_info),
            'score': float(scores[i]),
        }

        # Age prediction
        if age_outputs is not None:
          age_probs = age_outputs[i].numpy()
          age_idx = int(np.argmax(age_probs))
          person['age'] = {
              'group': AGE_GROUP_NAMES[age_idx],
              'group_id': age_idx,
              'confidence': float(age_probs[age_idx]),
              'probabilities': {
                  name: float(prob)
                  for name, prob in zip(AGE_GROUP_NAMES, age_probs)
              }
          }

        # Gender prediction
        if gender_outputs is not None:
          gender_probs = gender_outputs[i].numpy()
          gender_idx = int(np.argmax(gender_probs))
          person['gender'] = {
              'label': GENDER_NAMES[gender_idx],
              'label_id': gender_idx,
              'confidence': float(gender_probs[gender_idx]),
          }

        # Behavior prediction (multi-label)
        if behavior_outputs is not None:
          behavior_probs = behavior_outputs[i].numpy()
          person['behaviors'] = []
          for j, (name, prob) in enumerate(zip(BEHAVIOR_NAMES, behavior_probs)):
            if prob >= 0.5:
              person['behaviors'].append({
                  'label': name,
                  'label_id': j,
                  'confidence': float(prob),
              })
          # Also include top behavior if none pass threshold
          if not person['behaviors']:
            top_idx = int(np.argmax(behavior_probs))
            person['behaviors'].append({
                'label': BEHAVIOR_NAMES[top_idx],
                'label_id': top_idx,
                'confidence': float(behavior_probs[top_idx]),
            })

        results['persons'].append(person)

    # Distance matrix
    if 'distance_outputs' in outputs:
      dist_outputs = outputs['distance_outputs']
      if 'distance_matrix' in dist_outputs:
        dm = dist_outputs['distance_matrix'][0].numpy()
        n = results['num_persons']
        results['distance_matrix'] = dm[:n, :n].tolist()

    # Density map
    if 'density_map' in outputs:
      results['density_map'] = outputs['density_map'][0].numpy()

    # Compute statistics
    results['statistics'] = self._compute_statistics(results)

    return results

  def _scale_box_to_original(
      self,
      box: np.ndarray,
      image_info: Dict[str, Any]
  ) -> Dict[str, float]:
    """Scale box coordinates back to original image size.

    Args:
      box: Box in [ymin, xmin, ymax, xmax] format, normalized.
      image_info: Image information dict.

    Returns:
      Box dict with pixel coordinates.
    """
    orig_h = float(image_info['original_height'].numpy())
    orig_w = float(image_info['original_width'].numpy())

    return {
        'ymin': float(box[0] * orig_h),
        'xmin': float(box[1] * orig_w),
        'ymax': float(box[2] * orig_h),
        'xmax': float(box[3] * orig_w),
    }

  def _compute_statistics(
      self,
      results: Dict[str, Any]
  ) -> Dict[str, Any]:
    """Compute crowd statistics from analysis results.

    Args:
      results: Analysis results dict.

    Returns:
      Statistics dict.
    """
    stats = {
        'total_persons': results['num_persons'],
        'age_distribution': {},
        'gender_distribution': {},
        'behavior_distribution': {},
        'distance_stats': {},
    }

    if not results['persons']:
      return stats

    # Age distribution
    age_counts = {name: 0 for name in AGE_GROUP_NAMES}
    for person in results['persons']:
      if 'age' in person:
        age_counts[person['age']['group']] += 1
    stats['age_distribution'] = {
        k: v / results['num_persons']
        for k, v in age_counts.items()
    }

    # Gender distribution
    gender_counts = {name: 0 for name in GENDER_NAMES}
    for person in results['persons']:
      if 'gender' in person:
        gender_counts[person['gender']['label']] += 1
    stats['gender_distribution'] = {
        k: v / results['num_persons']
        for k, v in gender_counts.items()
    }

    # Behavior distribution
    behavior_counts = {name: 0 for name in BEHAVIOR_NAMES}
    for person in results['persons']:
      if 'behaviors' in person:
        for behavior in person['behaviors']:
          behavior_counts[behavior['label']] += 1
    total_behaviors = sum(behavior_counts.values())
    if total_behaviors > 0:
      stats['behavior_distribution'] = {
          k: v / total_behaviors
          for k, v in behavior_counts.items()
          if v > 0
      }

    # Distance statistics
    if results['distance_matrix'] and len(results['distance_matrix']) > 1:
      dm = np.array(results['distance_matrix'])
      # Get upper triangle (excluding diagonal)
      triu_indices = np.triu_indices(len(dm), k=1)
      distances = dm[triu_indices]

      if len(distances) > 0:
        stats['distance_stats'] = {
            'min_distance': float(np.min(distances)),
            'max_distance': float(np.max(distances)),
            'mean_distance': float(np.mean(distances)),
            'median_distance': float(np.median(distances)),
            'close_contacts': int(np.sum(distances < 2.0)),  # < 2 meters
        }

    return stats

  def analyze_image(
      self,
      image: Union[str, np.ndarray, tf.Tensor]
  ) -> Dict[str, Any]:
    """Analyze a single image.

    Args:
      image: Image path, numpy array, or tensor.

    Returns:
      Analysis results dictionary.
    """
    # Preprocess
    image_batch, image_info = self.preprocess_image(image)

    # Run inference
    outputs = self._model(image_batch)

    # Postprocess
    results = self.postprocess_results(outputs, image_info)

    return results

  def analyze_batch(
      self,
      images: List[Union[str, np.ndarray]]
  ) -> List[Dict[str, Any]]:
    """Analyze a batch of images.

    Args:
      images: List of image paths or arrays.

    Returns:
      List of analysis results for each image.
    """
    results = []
    for image in images:
      results.append(self.analyze_image(image))
    return results

  def analyze_video(
      self,
      video_path: str,
      frame_interval: int = 1,
      max_frames: Optional[int] = None
  ) -> Generator[Dict[str, Any], None, None]:
    """Analyze a video frame by frame.

    Args:
      video_path: Path to video file.
      frame_interval: Process every nth frame.
      max_frames: Maximum number of frames to process.

    Yields:
      Analysis results for each processed frame.
    """
    import cv2

    cap = cv2.VideoCapture(video_path)
    frame_id = 0
    processed = 0

    while True:
      ret, frame = cap.read()
      if not ret:
        break

      if frame_id % frame_interval == 0:
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.analyze_image(frame_rgb)
        results['frame_id'] = frame_id
        results['timestamp'] = frame_id / cap.get(cv2.CAP_PROP_FPS)

        yield results
        processed += 1

        if max_frames and processed >= max_frames:
          break

      frame_id += 1

    cap.release()


def visualize_results(
    image: np.ndarray,
    results: Dict[str, Any],
    show_boxes: bool = True,
    show_attributes: bool = True,
    show_distances: bool = True
) -> np.ndarray:
  """Visualize analysis results on an image.

  Args:
    image: Original image as numpy array (RGB).
    results: Analysis results from CrowdAnalyzer.
    show_boxes: Whether to draw bounding boxes.
    show_attributes: Whether to show attribute labels.
    show_distances: Whether to draw distance lines.

  Returns:
    Image with visualizations drawn.
  """
  import cv2

  # Convert to BGR for OpenCV
  vis_image = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)

  colors = {
      'box': (0, 255, 0),
      'text_bg': (0, 0, 0),
      'text': (255, 255, 255),
      'close_distance': (0, 0, 255),
      'safe_distance': (0, 255, 0),
  }

  # Draw bounding boxes and labels
  for person in results['persons']:
    box = person['box']
    x1, y1 = int(box['xmin']), int(box['ymin'])
    x2, y2 = int(box['xmax']), int(box['ymax'])

    if show_boxes:
      cv2.rectangle(vis_image, (x1, y1), (x2, y2), colors['box'], 2)

    if show_attributes:
      # Build label text
      labels = [f"ID: {person['id']}"]
      if 'age' in person:
        labels.append(f"Age: {person['age']['group']}")
      if 'gender' in person:
        labels.append(f"Gender: {person['gender']['label']}")
      if 'behaviors' in person and person['behaviors']:
        behaviors_str = ', '.join(b['label'] for b in person['behaviors'][:2])
        labels.append(f"Behavior: {behaviors_str}")

      # Draw labels
      y_offset = y1 - 5
      for label in reversed(labels):
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(
            vis_image,
            (x1, y_offset - text_h - 5),
            (x1 + text_w + 5, y_offset),
            colors['text_bg'], -1)
        cv2.putText(
            vis_image, label, (x1 + 2, y_offset - 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['text'], 1)
        y_offset -= text_h + 8

  # Draw distance lines for close contacts
  if show_distances and results['distance_matrix']:
    dm = np.array(results['distance_matrix'])
    n = len(dm)

    for i in range(n):
      for j in range(i + 1, n):
        if dm[i, j] < 2.0:  # Close contact threshold
          p1 = results['persons'][i]['box']
          p2 = results['persons'][j]['box']

          c1 = (int((p1['xmin'] + p1['xmax']) / 2),
                int((p1['ymin'] + p1['ymax']) / 2))
          c2 = (int((p2['xmin'] + p2['xmax']) / 2),
                int((p2['ymin'] + p2['ymax']) / 2))

          cv2.line(vis_image, c1, c2, colors['close_distance'], 2)

          # Draw distance label
          mid = ((c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2)
          dist_label = f"{dm[i, j]:.1f}m"
          cv2.putText(
              vis_image, dist_label, mid,
              cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['close_distance'], 2)

  # Add statistics overlay
  stats = results.get('statistics', {})
  stats_text = [
      f"Total: {stats.get('total_persons', 0)} persons",
  ]
  if 'distance_stats' in stats:
      ds = stats['distance_stats']
      stats_text.append(f"Close contacts: {ds.get('close_contacts', 0)}")
      stats_text.append(f"Mean dist: {ds.get('mean_distance', 0):.1f}m")

  y = 30
  for text in stats_text:
    cv2.putText(
        vis_image, text, (10, y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    y += 25

  # Convert back to RGB
  return cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB)


if __name__ == '__main__':
  import argparse

  parser = argparse.ArgumentParser(description='Run crowd analysis inference')
  parser.add_argument('--model_path', required=True, help='Path to saved model')
  parser.add_argument('--image_path', required=True, help='Path to input image')
  parser.add_argument('--output_path', help='Path to save output image')
  parser.add_argument('--score_threshold', type=float, default=0.5)

  args = parser.parse_args()

  # Initialize analyzer
  analyzer = CrowdAnalyzer(
      model_path=args.model_path,
      score_threshold=args.score_threshold)

  # Run analysis
  results = analyzer.analyze_image(args.image_path)

  # Print results
  print(f"\nAnalysis Results:")
  print(f"  Total persons detected: {results['num_persons']}")
  print(f"\nStatistics:")
  for key, value in results['statistics'].items():
    print(f"  {key}: {value}")

  print(f"\nPer-person details:")
  for person in results['persons']:
    print(f"\n  Person {person['id']}:")
    print(f"    Score: {person['score']:.2f}")
    if 'age' in person:
      print(f"    Age: {person['age']['group']} ({person['age']['confidence']:.2f})")
    if 'gender' in person:
      print(f"    Gender: {person['gender']['label']} ({person['gender']['confidence']:.2f})")
    if 'behaviors' in person:
      behaviors = ', '.join(f"{b['label']}({b['confidence']:.2f})" for b in person['behaviors'])
      print(f"    Behaviors: {behaviors}")

  # Visualize and save if output path provided
  if args.output_path:
    import cv2
    image = cv2.imread(args.image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    vis_image = visualize_results(image_rgb, results)
    vis_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(args.output_path, vis_bgr)
    print(f"\nVisualization saved to: {args.output_path}")
