# Copyright 2020 DeepMind Technologies Limited. All Rights Reserved.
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
import functools
import os

from absl.testing import absltest
from absl.testing import parameterized
from dm_pix._src import augment
import jax
import jax.numpy as jnp
import numpy as np
import scipy
import tensorflow as tf

_IMG_SHAPE = (131, 111, 3)
_RAND_FLOATS_IN_RANGE = list(
    np.random.uniform(0., 1., size=(10,) + _IMG_SHAPE).astype(np.float32))
_RAND_FLOATS_OUT_OF_RANGE = list(
    np.random.uniform(-0.5, 1.5, size=(10,) + _IMG_SHAPE).astype(np.float32))
_KERNEL_SIZE = _IMG_SHAPE[0] / 10.


class _ImageAugmentationTest(parameterized.TestCase):
  """Runs tests for the various augments with the correct arguments."""

  def _test_fn_with_random_arg(self, images_list, jax_fn, reference_fn,
                               **kw_range):
    pass

  def _test_fn(self, images_list, jax_fn, reference_fn):
    pass

  def assertAllCloseTolerant(self, x, y):
    # Increase tolerance on TPU due to lower precision.
    tol = 1e-2 if jax.local_devices()[0].platform == "tpu" else 1e-4
    np.testing.assert_allclose(x, y, rtol=tol, atol=tol)
    self.assertEqual(x.dtype, y.dtype)

  @parameterized.named_parameters(("in_range", _RAND_FLOATS_IN_RANGE),
                                  ("out_of_range", _RAND_FLOATS_OUT_OF_RANGE))
  def test_adjust_brightness(self, images_list):
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=augment.adjust_brightness,
        reference_fn=tf.image.adjust_brightness,
        delta=(-0.5, 0.5))

    key = jax.random.PRNGKey(0)
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=functools.partial(augment.random_brightness, key),
        reference_fn=None,
        max_delta=(0, 0.5))

  @parameterized.named_parameters(("in_range", _RAND_FLOATS_IN_RANGE),
                                  ("out_of_range", _RAND_FLOATS_OUT_OF_RANGE))
  def test_adjust_contrast(self, images_list):
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=augment.adjust_contrast,
        reference_fn=tf.image.adjust_contrast,
        factor=(0.5, 1.5))
    key = jax.random.PRNGKey(0)
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=functools.partial(augment.random_contrast, key, upper=1),
        reference_fn=None,
        lower=(0, 0.9))

  # Doesn't make sense outside of [0, 1].
  @parameterized.named_parameters(("in_range", _RAND_FLOATS_IN_RANGE))
  def test_adjust_gamma(self, images_list):
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=augment.adjust_gamma,
        reference_fn=tf.image.adjust_gamma,
        gamma=(0.5, 1.5))
    key = jax.random.PRNGKey(0)
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=functools.partial(augment.random_gamma, key, min_gamma=1),
        reference_fn=None,
        max_gamma=(1.5, 1.9))

  @parameterized.named_parameters(("in_range", _RAND_FLOATS_IN_RANGE),
                                  ("out_of_range", _RAND_FLOATS_OUT_OF_RANGE))
  def test_adjust_saturation(self, images_list):
    # tf.image.adjust_saturation has a buggy implementation when the green and
    # blue channels have very close values that don't match the red channel.
    # This is due to a rounding error in http://shortn/_ETSJsEwUj5
    # if (g - b) < 0 but small enough that (hh + 1) == 1.
    # Eg: tf.image.adjust_saturation([[[0.75, 0.0369078, 0.0369079]]], 1.0)
    #     -> [[[0.03690779, 0.03690779, 0.03690779]]]
    # Perturb the inputs slightly so that this doesn't happen.
    def perturb(rgb):
      rgb_new = np.copy(rgb)
      rgb_new[..., 1] += 0.001 * (np.abs(rgb[..., 2] - rgb[..., 1]) < 1e-3)
      return rgb_new

    images_list = list(map(perturb, images_list))
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=augment.adjust_saturation,
        reference_fn=tf.image.adjust_saturation,
        factor=(0.5, 1.5))
    key = jax.random.PRNGKey(0)
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=functools.partial(augment.random_saturation, key, upper=1),
        reference_fn=None,
        lower=(0, 0.9))

  # CPU TF uses a different hue adjustment method outside of the [0, 1] range.
  # Disable out-of-range tests.
  @parameterized.named_parameters(
      ("in_range", _RAND_FLOATS_IN_RANGE),)
  def test_adjust_hue(self, images_list):
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=augment.adjust_hue,
        reference_fn=tf.image.adjust_hue,
        delta=(-0.5, 0.5))
    key = jax.random.PRNGKey(0)
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=functools.partial(augment.random_hue, key),
        reference_fn=None,
        max_delta=(0, 0.5))

  @parameterized.named_parameters(("in_range", _RAND_FLOATS_IN_RANGE),
                                  ("out_of_range", _RAND_FLOATS_OUT_OF_RANGE))
  def test_rot90(self, images_list):
    self._test_fn(
        images_list,
        jax_fn=lambda img: augment.rot90(img, k=1),
        reference_fn=lambda img: tf.image.rot90(img, k=1))
    self._test_fn(
        images_list,
        jax_fn=lambda img: augment.rot90(img, k=2),
        reference_fn=lambda img: tf.image.rot90(img, k=2))
    self._test_fn(
        images_list,
        jax_fn=lambda img: augment.rot90(img, k=3),
        reference_fn=lambda img: tf.image.rot90(img, k=3))

  # The functions below don't have a TF equivalent to compare to, we just check
  # that they run.
  @parameterized.named_parameters(("in_range", _RAND_FLOATS_IN_RANGE),
                                  ("out_of_range", _RAND_FLOATS_OUT_OF_RANGE))
  def test_flip(self, images_list):
    self._test_fn(
        images_list,
        jax_fn=augment.flip_left_right,
        reference_fn=tf.image.flip_left_right)
    self._test_fn(
        images_list,
        jax_fn=augment.flip_up_down,
        reference_fn=tf.image.flip_up_down)
    key = jax.random.PRNGKey(0)
    self._test_fn(
        images_list,
        jax_fn=functools.partial(augment.random_flip_left_right, key),
        reference_fn=None)
    self._test_fn(
        images_list,
        jax_fn=functools.partial(augment.random_flip_up_down, key),
        reference_fn=None)
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=functools.partial(augment.random_flip_left_right, key),
        reference_fn=None,
        probability=(0., 1.))
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=functools.partial(augment.random_flip_up_down, key),
        reference_fn=None,
        probability=(0., 1.))

  def test_random_flip_up_down_channel_axis(self):
    image = jnp.arange(2 * 3 * 4, dtype=jnp.float32).reshape((3, 2, 4))
    result = augment.random_flip_up_down(
        jax.random.PRNGKey(0), image, probability=1., channel_axis=0)
    np.testing.assert_array_equal(result, jnp.flip(image, axis=1))

  def test_random_flip_left_right_channel_axis(self):
    image = jnp.arange(2 * 3 * 4, dtype=jnp.float32).reshape((3, 2, 4))
    result = augment.random_flip_left_right(
        jax.random.PRNGKey(0), image, probability=1., channel_axis=0)
    np.testing.assert_array_equal(result, jnp.flip(image, axis=2))

  # Due to a bug in scipy we cannot test all available modes, refer to these
  # issues for more information: https://github.com/jax-ml/jax/issues/11097,
  # https://github.com/jax-ml/jax/issues/11097
  @parameterized.product(
      parameters_base=[
          ("in_range", "nearest", 0),
          ("in_range", "nearest", 1),
          ("in_range", "mirror", 1),
          ("out_of_range", "nearest", 0),
          ("out_of_range", "nearest", 1),
          ("out_of_range", "mirror", 1),
      ],
      channel_axis=(-1, 0),
  )
  def test_affine_transform(self, parameters_base, channel_axis):
    images_list_type, mode, order = parameters_base
    if images_list_type == "in_range":
      images_list = _RAND_FLOATS_IN_RANGE
    elif images_list_type == "out_of_range":
      images_list = _RAND_FLOATS_OUT_OF_RANGE
    else:
      raise ValueError(f"{images_list_type} not a valid image list for tests.")

    def reference_fn(image, **kwargs):
      # The matrix and offset are given in HWC order, so the SciPy reference
      # is applied to the HWC version of the image.
      if channel_axis == -1:
        return scipy.ndimage.affine_transform(image, **kwargs)
      transformed = scipy.ndimage.affine_transform(
          np.moveaxis(image, channel_axis, -1), **kwargs
      )
      return np.moveaxis(transformed, -1, channel_axis)

    if channel_axis != -1:
      images_list = [np.moveaxis(x, -1, channel_axis) for x in images_list]

    # (ndim, ndim) no offset
    self._test_fn(
        images_list,
        jax_fn=functools.partial(
            augment.affine_transform,
            matrix=np.eye(3),
            mode=mode,
            order=order,
            channel_axis=channel_axis,
        ),
        reference_fn=functools.partial(
            reference_fn, matrix=np.eye(3), order=order, mode=mode
        ),
    )

    # (ndim, ndim) with offset
    matrix = jnp.array([[-0.5, 0.2, 0.0], [0.8, 0.5, 0.0], [0.0, 0.0, 1.0]])
    offset = jnp.array([40.0, 32.0, 0.0])
    self._test_fn(
        images_list,
        jax_fn=functools.partial(
            augment.affine_transform,
            matrix=matrix,
            mode=mode,
            offset=offset,
            order=order,
            channel_axis=channel_axis,
        ),
        reference_fn=functools.partial(
            reference_fn, matrix=matrix, offset=offset, order=order, mode=mode
        ),
    )

    # (ndim + 1, ndim + 1)
    matrix = jnp.array(
        [[0.4, 0.2, 0, -10], [0.2, -0.5, 0, 5], [0, 0, 1, 0], [0, 0, 0, 1]]
    )
    self._test_fn(
        images_list,
        jax_fn=functools.partial(
            augment.affine_transform,
            matrix=matrix,
            mode=mode,
            order=order,
            channel_axis=channel_axis,
        ),
        reference_fn=functools.partial(
            reference_fn, matrix=matrix, order=order, mode=mode
        ),
    )

    # (ndim, ndim + 1)
    matrix = jnp.array([[0.4, 0.2, 0, -10], [0.2, -0.5, 0, 5], [0, 0, 1, 0]])
    self._test_fn(
        images_list,
        jax_fn=functools.partial(
            augment.affine_transform,
            matrix=matrix,
            mode=mode,
            order=order,
            channel_axis=channel_axis,
        ),
        reference_fn=functools.partial(
            reference_fn, matrix=matrix, order=order, mode=mode
        ),
    )

    # (ndim,)
    matrix = jnp.array([0.4, 0.2, 1])
    self._test_fn(
        images_list,
        jax_fn=functools.partial(
            augment.affine_transform,
            matrix=matrix,
            mode=mode,
            order=order,
            channel_axis=channel_axis,
        ),
        reference_fn=functools.partial(
            reference_fn, matrix=matrix, order=order, mode=mode
        ),
    )

  @parameterized.product(
      parameters_base=[
          ("in_range", "nearest", 0),
          ("in_range", "nearest", 1),
          ("in_range", "mirror", 1),
          ("in_range", "constant", 1),
          ("out_of_range", "nearest", 0),
          ("out_of_range", "nearest", 1),
          ("out_of_range", "mirror", 1),
          ("out_of_range", "constant", 1),
      ],
      cval=(0.0, 1.0, -2.0),
      angle=(0.0, np.pi / 4, -np.pi / 4),
      channel_axis=(-1, 0),
  )
  def test_rotate(self, parameters_base, cval, angle, channel_axis):
    images_list_type, mode, order = parameters_base
    if images_list_type == "in_range":
      images_list = _RAND_FLOATS_IN_RANGE
    elif images_list_type == "out_of_range":
      images_list = _RAND_FLOATS_OUT_OF_RANGE
    else:
      raise ValueError(f"{images_list_type} not a valid image list for tests.")
    if channel_axis == -1:
      axes = (1, 0)  # SciPy's default, rotating the H and W axes of HWC.
    else:
      images_list = [np.moveaxis(x, -1, channel_axis) for x in images_list]
      axes = (2, 1)  # The H and W axes of CHW.
    self._test_fn(
        images_list,
        jax_fn=functools.partial(
            augment.rotate,
            angle=angle,
            mode=mode,
            order=order,
            cval=cval,
            channel_axis=channel_axis,
        ),
        reference_fn=functools.partial(
            scipy.ndimage.rotate,
            angle=angle * 180 / np.pi,  # SciPy uses degrees.
            axes=axes,
            order=order,
            mode=mode,
            cval=cval,
            reshape=False,
        ),
    )

  @parameterized.named_parameters(("in_range", _RAND_FLOATS_IN_RANGE),
                                  ("out_of_range", _RAND_FLOATS_OUT_OF_RANGE))
  def test_solarize(self, images_list):
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=augment.solarize,
        reference_fn=None,
        threshold=(0., 1.))

  @parameterized.named_parameters(("in_range", _RAND_FLOATS_IN_RANGE),
                                  ("out_of_range", _RAND_FLOATS_OUT_OF_RANGE))
  def test_gaussian_blur(self, images_list):
    blur_fn = functools.partial(augment.gaussian_blur, kernel_size=_KERNEL_SIZE)
    self._test_fn_with_random_arg(
        images_list, jax_fn=blur_fn, reference_fn=None, sigma=(0.1, 2.0))

  @parameterized.named_parameters(("in_range", _RAND_FLOATS_IN_RANGE),
                                  ("out_of_range", _RAND_FLOATS_OUT_OF_RANGE))
  def test_random_crop(self, images_list):
    key = jax.random.PRNGKey(43)
    crop_fn = lambda img: augment.random_crop(key, img, (100, 100, 3))
    self._test_fn(images_list, jax_fn=crop_fn, reference_fn=None)

  @parameterized.named_parameters(("in_range", _RAND_FLOATS_IN_RANGE),
                                  ("out_of_range", _RAND_FLOATS_OUT_OF_RANGE))
  def test_elastic_deformation(self, images_list):
    key = jax.random.PRNGKey(43)
    alpha = 10.
    sigma = 5.
    elastic_deformation = functools.partial(
        augment.elastic_deformation,
        key,
        alpha=alpha,
        sigma=sigma,
    )
    # Due to the difference between random number generation in numpy (in
    # reference function) and JAX's for the displacement fields we cannot test
    # this against some of the available functions. At the time of writing open
    # source options are either unmaintained or are not readily available.
    self._test_fn(
        images_list,
        jax_fn=elastic_deformation,
        reference_fn=None,
    )
    elastic_deformation = functools.partial(
        augment.elastic_deformation,
        key,
        sigma=sigma)
    # Sigma has to be constant for jit since kernel_size is derived from it.
    self._test_fn_with_random_arg(
        images_list,
        jax_fn=elastic_deformation,
        reference_fn=None,
        alpha=(40, 80))

  @parameterized.product(
      images_list=(_RAND_FLOATS_IN_RANGE, _RAND_FLOATS_OUT_OF_RANGE),
      height=(131, 111, 1, 88),
      width=(111, 105, 1, 40),
  )
  def test_center_crop(self, images_list, height, width):
    center_crop = functools.partial(
        augment.center_crop,
        height=height,
        width=width,
    )
    # Using layer as reference as other tf utility functions are not exactly
    # this same center crop:
    # - tf.image.crop_and_resize
    # - tf.image.central_crop
    reference = tf.keras.layers.CenterCrop(
        height=height,
        width=width,
    )
    self._test_fn(images_list, jax_fn=center_crop, reference_fn=reference)

  @parameterized.product(
      images_list=(_RAND_FLOATS_IN_RANGE, _RAND_FLOATS_OUT_OF_RANGE),
      target_height=(156, 131, 200, 251),
      target_width=(156, 111, 200, 251),
  )
  def test_pad_to_size(self, images_list, target_height, target_width):
    pad_fn = functools.partial(
        augment.pad_to_size,
        target_height=target_height,
        target_width=target_width,
        mode="constant",
        pad_kwargs={"constant_values": 0},
    )
    # We have to rely on `resize_with_crop_or_pad` as there are no pad to size
    # equivalents.
    reference_fn = functools.partial(
        tf.image.resize_with_crop_or_pad,
        target_height=target_height,
        target_width=target_width,
    )

    self._test_fn(images_list, jax_fn=pad_fn, reference_fn=reference_fn)

  @parameterized.product(
      images_list=(_RAND_FLOATS_IN_RANGE, _RAND_FLOATS_OUT_OF_RANGE),
      target_height=(156, 138, 200, 251),
      target_width=(156, 138, 200, 251),
  )
  def test_resize_with_crop_or_pad(
      self, images_list, target_height, target_width
  ):
    resize_crop_or_pad = functools.partial(
        augment.resize_with_crop_or_pad,
        target_height=target_height,
        target_width=target_width,
        pad_mode="constant",
        pad_kwargs={"constant_values": 0},
    )
    reference_fn = functools.partial(
        tf.image.resize_with_crop_or_pad,
        target_height=target_height,
        target_width=target_width,
    )

    self._test_fn(
        images_list, jax_fn=resize_crop_or_pad, reference_fn=reference_fn
    )


class TestMatchReference(_ImageAugmentationTest):

  def _test_fn_with_random_arg(
      self, images_list, jax_fn, reference_fn, **kw_range
  ):
    if reference_fn is None:
      return
    assert len(kw_range) == 1
    kw_name, (random_min, random_max) = list(kw_range.items())[0]
    for image_rgb in images_list:
      argument = np.random.uniform(random_min, random_max, size=())
      adjusted_jax = jax_fn(image_rgb, **{kw_name: argument})
      adjusted_reference = reference_fn(image_rgb, argument)
      if hasattr(adjusted_reference, "numpy"):
        adjusted_reference = adjusted_reference.numpy()
      self.assertAllCloseTolerant(adjusted_jax, adjusted_reference)

  def _test_fn(self, images_list, jax_fn, reference_fn):
    if reference_fn is None:
      return
    for image_rgb in images_list:
      adjusted_jax = jax_fn(image_rgb)
      adjusted_reference = reference_fn(image_rgb)
      if hasattr(adjusted_reference, "numpy"):
        adjusted_reference = adjusted_reference.numpy()
      self.assertAllCloseTolerant(adjusted_jax, adjusted_reference)


class TestVmap(_ImageAugmentationTest):

  def _test_fn_with_random_arg(self, images_list, jax_fn, reference_fn,
                               **kw_range):
    del reference_fn  # unused.
    assert len(kw_range) == 1
    kw_name, (random_min, random_max) = list(kw_range.items())[0]
    arguments = [
        np.random.uniform(random_min, random_max, size=()) for _ in images_list
    ]
    fn_vmap = jax.vmap(jax_fn)
    outputs_vmaped = list(
        fn_vmap(
            np.stack(images_list, axis=0),
            **{kw_name: np.stack(arguments, axis=0)}))
    assert len(images_list) == len(outputs_vmaped)
    assert len(images_list) == len(arguments)
    for image_rgb, argument, adjusted_vmap in zip(images_list, arguments,
                                                  outputs_vmaped):
      adjusted_jax = jax_fn(image_rgb, **{kw_name: argument})
      self.assertAllCloseTolerant(adjusted_jax, adjusted_vmap)

  def _test_fn(self, images_list, jax_fn, reference_fn):
    del reference_fn  # unused.
    fn_vmap = jax.vmap(jax_fn)
    outputs_vmaped = list(fn_vmap(np.stack(images_list, axis=0)))
    assert len(images_list) == len(outputs_vmaped)
    for image_rgb, adjusted_vmap in zip(images_list, outputs_vmaped):
      adjusted_jax = jax_fn(image_rgb)
      self.assertAllCloseTolerant(adjusted_jax, adjusted_vmap)


class TestJit(_ImageAugmentationTest):

  def _test_fn_with_random_arg(self, images_list, jax_fn, reference_fn,
                               **kw_range):
    del reference_fn  # unused.
    assert len(kw_range) == 1
    kw_name, (random_min, random_max) = list(kw_range.items())[0]
    jax_fn_jitted = jax.jit(jax_fn)
    for image_rgb in images_list:
      argument = np.random.uniform(random_min, random_max, size=())
      adjusted_jax = jax_fn(image_rgb, **{kw_name: argument})
      adjusted_jit = jax_fn_jitted(image_rgb, **{kw_name: argument})
      self.assertAllCloseTolerant(adjusted_jax, adjusted_jit)

  def _test_fn(self, images_list, jax_fn, reference_fn):
    del reference_fn  # unused.
    jax_fn_jitted = jax.jit(jax_fn)
    for image_rgb in images_list:
      adjusted_jax = jax_fn(image_rgb)
      adjusted_jit = jax_fn_jitted(image_rgb)
      self.assertAllCloseTolerant(adjusted_jax, adjusted_jit)


class SobelEdgesTest(parameterized.TestCase):

  @parameterized.parameters((3, -1), (3, 0), (4, 3), (4, -3))
  def test_matches_tensorflow(self, rank, channel_axis):
    images = np.random.default_rng(0).random((2, 5, 7, 3), dtype=np.float32)
    expected = tf.image.sobel_edges(tf.constant(images)).numpy()
    if rank == 3:
      images = images[0]
      expected = expected[0]
    images = np.moveaxis(images, -1, channel_axis)
    expected = np.moveaxis(expected, -2, channel_axis % rank)
    edges = jax.jit(
        functools.partial(augment.sobel_edges, channel_axis=channel_axis)
    )(images)
    np.testing.assert_allclose(edges, expected, atol=1e-6)

  def test_direction_and_boundary(self):
    ramp = jnp.arange(5, dtype=jnp.float32)
    image = jnp.stack(jnp.meshgrid(ramp, ramp), axis=-1)
    edges = augment.sobel_edges(image)
    np.testing.assert_array_equal(edges[2, 2], [[0, 8], [8, 0]])
    np.testing.assert_array_equal(edges[0, 0], np.zeros((2, 2)))

  def test_vmap_and_grad(self):
    images = jnp.arange(48, dtype=jnp.float32).reshape(2, 3, 4, 2)
    np.testing.assert_array_equal(
        jax.vmap(augment.sobel_edges)(images), augment.sobel_edges(images)
    )
    grad = jax.grad(lambda x: augment.sobel_edges(x)[1, 1, 0, 1])(images[0])
    np.testing.assert_array_equal(grad[1, :, 0], [-2, 0, 2, 0])
    np.testing.assert_array_equal(grad[..., 1], jnp.zeros((3, 4)))

  def test_small_image(self):
    with self.assertRaisesRegex(ValueError, "at least 2"):
      augment.sobel_edges(jnp.ones((1, 3, 1)))


class TestCustom(parameterized.TestCase):
  """Tests custom logic that is not covered by reference functions."""

  @parameterized.product(
      shape_and_axis=(
          ((5, 7, 3), 2),
          ((5, 7, 3), -1),
          ((3, 5, 7), 0),
          ((3, 5, 7), -3),
          ((2, 5, 7, 3), 3),
          ((2, 5, 7, 3), -1),
          ((2, 3, 5, 7), 1),
          ((2, 3, 5, 7), -3),
      ),
      padding=("SAME", "VALID"),
      jitted=(False, True),
  )
  def test_gaussian_blur_channel_axis(self, shape_and_axis, padding, jitted):
    shape, channel_axis = shape_and_axis
    image = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    image /= image.size
    sigma = 0.8
    weights = np.exp(-np.arange(-1, 2, dtype=np.float64)**2 / (2 * sigma**2))
    weights /= weights.sum()
    kernel = np.outer(weights, weights)

    # Filter each channel independently in the reference implementation.
    channels_last = np.moveaxis(image, channel_axis, -1)
    if image.ndim == 3:
      channels_last = channels_last[np.newaxis]
    expected = np.stack([
        np.stack([
            scipy.signal.convolve2d(channel, kernel, mode=padding.lower())
            for channel in np.moveaxis(batch, -1, 0)
        ], axis=-1)
        for batch in channels_last
    ])
    if image.ndim == 3:
      expected = expected[0]
    expected = np.moveaxis(expected, -1, channel_axis)

    blur = functools.partial(
        augment.gaussian_blur, sigma=sigma, kernel_size=3,
        padding=padding, channel_axis=channel_axis)
    result = jax.jit(blur)(image) if jitted else blur(image)
    self.assertEqual(result.shape, expected.shape)
    self.assertEqual(result.dtype, image.dtype)
    tol = 1e-2 if jax.local_devices()[0].platform == "tpu" else 1e-6
    np.testing.assert_allclose(result, expected, rtol=tol, atol=tol)

  @parameterized.named_parameters(
      ("oversized_width", (5, 8, 1)),
      ("oversized_height", (11, 2, 1)),
      ("oversized_channels", (5, 2, 2)),
      ("negative_height", (-1, 2, 1)),
  )
  def test_random_crop_rejects_invalid_size_in_any_dimension(self, crop_sizes):
    image = jnp.zeros((10, 3, 1), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "Crop sizes"):
      augment.random_crop(jax.random.PRNGKey(0), image, crop_sizes)

  def test_random_crop_rejects_wrong_number_of_dimensions(self):
    image = jnp.zeros((10, 3, 1), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "number of crop_sizes"):
      augment.random_crop(jax.random.PRNGKey(0), image, (2, 2))

  def test_random_crop_matches_jitted_output(self):
    image = jnp.arange(30, dtype=jnp.float32).reshape((10, 3, 1))
    key = jax.random.PRNGKey(12)
    crop_sizes = (5, 2, 1)
    expected = augment.random_crop(key, image, crop_sizes)
    actual = jax.jit(augment.random_crop, static_argnums=2)(
        key, image, crop_sizes
    )
    self.assertEqual(actual.shape, crop_sizes)
    np.testing.assert_array_equal(actual, expected)

  @parameterized.product(
      images_list=(_RAND_FLOATS_IN_RANGE, _RAND_FLOATS_OUT_OF_RANGE),
      height=(250, 200),
      width=(250, 200),
      expected_height=(131, 131),
      expected_width=(111, 111),
  )
  def test_center_crop_size_bigger_than_original(
      self,
      images_list,
      height,
      width,
      expected_height,
      expected_width,
  ):
    output = augment.center_crop(
        image=jnp.array(images_list),
        height=height,
        width=width,
    )

    self.assertEqual(output.shape[1], expected_height)
    self.assertEqual(output.shape[2], expected_width)

  @parameterized.product(
      images_list=(_RAND_FLOATS_IN_RANGE, _RAND_FLOATS_OUT_OF_RANGE),
      target_height=(55, 84),
      target_width=(55, 84),
      expected_height=(131, 131),
      expected_width=(111, 111),
  )
  def test_pad_to_size_when_target_size_smaller_than_original(
      self,
      images_list,
      target_height,
      target_width,
      expected_height,
      expected_width,
  ):
    output = augment.pad_to_size(
        image=jnp.array(images_list),
        target_height=target_height,
        target_width=target_width,
    )

    self.assertEqual(output.shape[1], expected_height)
    self.assertEqual(output.shape[2], expected_width)

  def test_pad_to_size_hwc_shape(self):
    image = jnp.zeros((4, 4, 3))
    result = augment.pad_to_size(
        image, target_height=6, target_width=6, channel_axis=-1
    )
    self.assertEqual(result.shape, (6, 6, 3))

  def test_pad_to_size_chw_shape(self):
    image = jnp.zeros((3, 4, 4))
    result = augment.pad_to_size(
        image, target_height=6, target_width=6, channel_axis=0
    )
    self.assertEqual(result.shape, (3, 6, 6))

  def test_pad_to_size_chw_values(self):
    image = jnp.ones((1, 1, 1))
    result = augment.pad_to_size(
        image, target_height=3, target_width=3, channel_axis=0
    )
    self.assertNotIsInstance(result, np.bool_)
    self.assertNotIsInstance(result, np.number)
    self.assertEqual(result.shape, (1, 3, 3))
    np.testing.assert_array_equal(result[0, 1, 1], 1.0)
    np.testing.assert_array_equal(result[0, 0, :], 0.0)
    np.testing.assert_array_equal(result[0, 2, :], 0.0)
    np.testing.assert_array_equal(result[0, :, 0], 0.0)
    np.testing.assert_array_equal(result[0, :, 2], 0.0)

  def test_pad_to_size_batch_chw_shape(self):
    image = jnp.zeros((2, 3, 4, 4))
    result = augment.pad_to_size(
        image, target_height=6, target_width=6, channel_axis=1
    )
    self.assertEqual(result.shape, (2, 3, 6, 6))

  @parameterized.named_parameters(
      ("nhwc", (0, 3, 5, 2), -1, (0, 7, 9, 2)),
      ("nchw", (0, 2, 3, 5), 1, (0, 2, 7, 9)),
      ("nchw_negative_axis", (0, 2, 3, 5), -3, (0, 2, 7, 9)),
  )
  def test_pad_to_size_preserves_empty_batch(
      self, shape, channel_axis, expected
  ):
    image = jnp.zeros(shape, dtype=jnp.float32)
    result = augment.pad_to_size(image, 7, 9, channel_axis=channel_axis)
    self.assertEqual(result.shape, expected)

  @parameterized.named_parameters(
      ("nhwc", (0, 3, 5, 2), -1, (0, 7, 9, 2)),
      ("nchw", (0, 2, 3, 5), -3, (0, 2, 7, 9)),
  )
  def test_resize_with_crop_or_pad_preserves_empty_batch(
      self, shape, channel_axis, expected
  ):
    image = jnp.zeros(shape, dtype=jnp.float32)
    result = augment.resize_with_crop_or_pad(
        image, 7, 9, channel_axis=channel_axis
    )
    self.assertEqual(result.shape, expected)

  def test_nonempty_batch_padding_is_unchanged(self):
    image = jnp.ones((2, 3, 5, 1), dtype=jnp.float32)
    result = augment.pad_to_size(image, 7, 9)
    self.assertEqual(result.shape, (2, 7, 9, 1))
    self.assertEqual(float(jnp.sum(result)), 30.0)

  def test_padding_empty_batch_is_jittable(self):
    image = jnp.zeros((0, 3, 5, 2), dtype=jnp.float32)
    result = jax.jit(lambda x: augment.pad_to_size(x, 7, 9))(image)
    self.assertEqual(result.shape, (0, 7, 9, 2))

  @parameterized.named_parameters(
      ("scalar", 0.0),
      ("0d_array", lambda: jnp.array(0.0)),
      ("1d_array", lambda: jnp.array([0.0])),
  )
  def test_zero_sigma_for_gaussian_blur(self, sigma):
    sigma = sigma() if callable(sigma) else sigma
    image = jax.random.uniform(jax.random.PRNGKey(0), shape=(4, 4, 3))
    result = augment.gaussian_blur(image, sigma=sigma, kernel_size=3)
    np.testing.assert_array_equal(result, image)
    result_jit = jax.jit(augment.gaussian_blur, static_argnames="kernel_size")(
        image, sigma=sigma, kernel_size=3
    )
    np.testing.assert_array_equal(result_jit, image)

  @parameterized.named_parameters(
      (
          "channels_last_3d",
          (6, 6, 3),
          -1,
          (slice(1, -1), slice(1, -1), slice(None)),
      ),
      (
          "channels_last_4d",
          (2, 6, 6, 3),
          -1,
          (slice(None), slice(1, -1), slice(1, -1), slice(None)),
      ),
      (
          "channels_first_3d",
          (3, 6, 6),
          -3,
          (slice(None), slice(1, -1), slice(1, -1)),
      ),
      (
          "channels_first_4d",
          (2, 3, 6, 6),
          -3,
          (slice(None), slice(None), slice(1, -1), slice(1, -1)),
      ),
  )
  def test_zero_sigma_valid_padding_for_gaussian_blur(
      self, shape, channel_axis, crop_slice
  ):
    image = jax.random.uniform(jax.random.PRNGKey(0), shape=shape)
    expected = image[crop_slice]
    result = augment.gaussian_blur(
        image,
        sigma=0.0,
        kernel_size=3,
        padding="VALID",
        channel_axis=channel_axis,
    )
    np.testing.assert_array_equal(result, expected)
    result_jit = jax.jit(
        augment.gaussian_blur,
        static_argnames=("kernel_size", "padding", "channel_axis"),
    )(
        image,
        sigma=0.0,
        kernel_size=3,
        padding="VALID",
        channel_axis=channel_axis,
    )
    np.testing.assert_array_equal(result_jit, expected)

  def test_gaussian_blur_valid_padding_nonzero_sigma(self):
    image = jax.random.uniform(jax.random.PRNGKey(0), shape=(6, 6, 3))
    result = augment.gaussian_blur(
        image, sigma=1.0, kernel_size=3, padding="VALID"
    )
    self.assertEqual(result.shape, (4, 4, 3))
    result_jit = jax.jit(
        augment.gaussian_blur, static_argnames=("kernel_size", "padding")
    )(image, sigma=1.0, kernel_size=3, padding="VALID")
    np.testing.assert_array_equal(result, result_jit)

  def test_gaussian_blur_sigma_types(self):
    image = jax.random.uniform(jax.random.PRNGKey(0), shape=(4, 4, 3))
    expected = augment.gaussian_blur(image, sigma=0.5, kernel_size=3)
    for sigma in (jnp.array(0.5), jnp.array([0.5])):
      result = augment.gaussian_blur(image, sigma=sigma, kernel_size=3)
      np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)

  def test_negative_scalar_sigma_for_gaussian_blur(self):
    image = jnp.zeros((4, 4, 3))
    with self.assertRaises(AssertionError):
      augment.gaussian_blur(image, sigma=-1.0, kernel_size=3)

  @parameterized.product(
      sizes=[
          ((4, 6), (3, 5)),
          ((5, 7), (2, 4)),
          ((4, 4), (3, 3)),
          ((3, 3), (2, 2)),
          ((4, 5), (6, 3)),
          ((1, 4), (1, 1)),
      ],
      batched=[False, True],
      channels_first=[False, True],
  )
  def test_center_crop_matches_integer_margin_reference(
      self, sizes, batched, channels_first
  ):
    (height, width), (out_h, out_w) = sizes
    image = np.arange(height * width * 2, dtype=np.float32).reshape(
        height, width, 2
    )
    top, left = max((height - out_h) // 2, 0), max((width - out_w) // 2, 0)
    expected = image[
        top : top + min(height, out_h), left : left + min(width, out_w)
    ]
    if batched:
      image = np.stack([image, image + 100])
      expected = np.stack([expected, expected + 100])
    if channels_first:
      image = np.moveaxis(image, -1, -3)
      expected = np.moveaxis(expected, -1, -3)
    axis = -3 if channels_first else -1
    fn = lambda x: augment.center_crop(x, out_h, out_w, channel_axis=axis)
    for evaluate in (fn, jax.jit(fn)):
      np.testing.assert_array_equal(evaluate(jnp.asarray(image)), expected)

  @parameterized.parameters(
      (3, 5, 4, 6), (3, 4, 6, 7), (4, 3, 5, 6), (1, 1, 2, 2)
  )
  def test_padding_then_cropping_returns_every_original_pixel(
      self, h, w, ph, pw
  ):
    image = jnp.arange(h * w * 3, dtype=jnp.float32).reshape(h, w, 3)
    padded = augment.pad_to_size(image, ph, pw)
    recovered = augment.center_crop(padded, h, w)
    np.testing.assert_array_equal(recovered, image)
    gradient = jax.grad(
        lambda x: augment.center_crop(
            augment.pad_to_size(x, ph, pw), h, w
        ).sum()
    )(image)
    np.testing.assert_array_equal(gradient, jnp.ones_like(image))

  @parameterized.parameters((4, 6, 3, 5), (4, 5, 7, 2), (7, 4, 2, 7))
  def test_resize_with_crop_or_pad_matches_tensorflow(self, h, w, th, tw):
    image = np.arange(2 * h * w * 3, dtype=np.float32).reshape(2, h, w, 3)
    expected = tf.image.resize_with_crop_or_pad(image, th, tw).numpy()
    actual = augment.resize_with_crop_or_pad(jnp.asarray(image), th, tw)
    np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
  os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
  jax.config.update("jax_default_matmul_precision", "float32")
  absltest.main()
