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
import colorsys
import enum
import functools
import os
from typing import Sequence

from absl.testing import parameterized
import chex
from dm_pix._src import augment
from dm_pix._src import color_conversion
import jax
import jax.numpy as jnp
import numpy as np
import tensorflow as tf

_NUM_IMAGES = 100
_IMG_SHAPE = (16, 16, 3)
_FLAT_IMG_SHAPE = (_IMG_SHAPE[0] * _IMG_SHAPE[1], _IMG_SHAPE[2])
_QUANTISATIONS = (None, 16, 2)


@enum.unique
class TestImages(enum.Enum):
  """Enum classes representing random images with (low, high, num_images)."""
  RAND_FLOATS_IN_RANGE = (0., 1., _NUM_IMAGES)
  RAND_FLOATS_OUT_OF_RANGE = (-0.5, 1.5, _NUM_IMAGES)
  ALL_ONES = (1., 1., 1)
  ALL_ZEROS = (0., 0., 1)


def generate_test_images(
    low: float,
    high: float,
    num_images: int,
) -> Sequence[chex.Array]:
  images = np.random.uniform(
      low=low,
      high=high,
      size=(num_images,) + _IMG_SHAPE,
  )
  return list(images.astype(np.float32))


class ColorConversionTest(
    chex.TestCase,
    parameterized.TestCase,
):

  @chex.all_variants
  @parameterized.product(
      test_images=[
          TestImages.RAND_FLOATS_IN_RANGE,
          TestImages.RAND_FLOATS_OUT_OF_RANGE,
          TestImages.ALL_ONES,
          TestImages.ALL_ZEROS,
      ],
      channel_last=[True, False],
  )
  def test_hsv_to_rgb(self, test_images, channel_last):
    channel_axis = -1 if channel_last else -3
    hsv_to_rgb = self.variant(
        functools.partial(
            color_conversion.hsv_to_rgb, channel_axis=channel_axis))
    hsv = None
    for hsv in generate_test_images(*test_images.value):
      hsv = np.clip(hsv, 0., 1.)
      rgb_tf = tf.image.hsv_to_rgb(hsv).numpy()
      if not channel_last:
        hsv = hsv.swapaxes(-1, -3)
      rgb_jax = hsv_to_rgb(hsv)
      if not channel_last:
        rgb_jax = rgb_jax.swapaxes(-1, -3)
      np.testing.assert_allclose(rgb_jax, rgb_tf, rtol=1e-3, atol=1e-3)
    assert hsv is not None

    # Check that taking gradients through the conversion function does not
    # create NaNs, which might happen due to some division by zero.
    # We're only testing the gradients of a single image rather than all test
    # images to avoid making the tests run too slow.
    jacobian = jax.jacrev(hsv_to_rgb)(hsv)
    self.assertFalse(jnp.isnan(jacobian).any(), "NaNs in HSV to RGB gradients")

  @chex.all_variants
  @parameterized.product(
      test_images=[
          TestImages.RAND_FLOATS_IN_RANGE,
          TestImages.RAND_FLOATS_OUT_OF_RANGE,
          TestImages.ALL_ONES,
          TestImages.ALL_ZEROS,
      ],
      channel_last=[True, False],
  )
  def test_rgb_to_hsv(self, test_images, channel_last):
    channel_axis = -1 if channel_last else -3
    rgb_to_hsv = self.variant(
        functools.partial(
            color_conversion.rgb_to_hsv, channel_axis=channel_axis))
    for rgb in generate_test_images(*test_images.value):
      hsv_tf = tf.image.rgb_to_hsv(rgb).numpy()
      if not channel_last:
        rgb = rgb.swapaxes(-1, -3)  # pyrefly: ignore[bad-argument-type]
      hsv_jax = rgb_to_hsv(rgb)
      if not channel_last:
        hsv_jax = hsv_jax.swapaxes(-1, -3)
      np.testing.assert_allclose(hsv_jax, hsv_tf, rtol=1e-3, atol=1e-3)

    # Check that taking gradients through the conversion function does not
    # create NaNs, which might happen due to some division by zero.
    # We're only testing the gradients of a single image rather than all test
    # images to avoid making the tests run too slow.
    rgb = generate_test_images(*test_images.value)[0]
    if not channel_last:
      rgb = rgb.swapaxes(-1, -3)  # pyrefly: ignore[bad-argument-type]
    jacobian = jax.jacrev(rgb_to_hsv)(rgb)
    self.assertFalse(jnp.isnan(jacobian).any(), "NaNs in RGB to HSV gradients")

  def test_rgb_to_hsv_subnormals(self):

    # Create a tensor that will contain some subnormal floating points.
    img = jnp.zeros((5, 5, 3))
    img = img.at[2, 2, 1].set(1)
    blurred_img = augment.gaussian_blur(img, sigma=0.08, kernel_size=5.)
    fun = lambda x: color_conversion.rgb_to_hsv(x).sum()
    grad_fun = jax.grad(fun)

    grad = grad_fun(blurred_img)
    self.assertFalse(jnp.isnan(grad).any(), "NaNs in RGB to HSV gradients")

  @parameterized.parameters(jnp.bfloat16, jnp.float16, jnp.float32)
  def test_rgb_to_hsv_keeps_8bit_levels(self, dtype):
    levels = jnp.arange(256, dtype=jnp.float32) / 255.
    # One row of 256 levels for each of pure red, green and blue.
    rgb = (jnp.eye(3)[:, None, :] * levels[None, :, None]).astype(dtype)

    hsv = color_conversion.rgb_to_hsv(rgb)

    self.assertEqual(hsv.dtype, dtype)
    np.testing.assert_array_equal(hsv[..., 2], rgb.max(axis=-1))
    np.testing.assert_array_equal(hsv[:, 1:, 1], jnp.ones((3, 255), dtype))
    np.testing.assert_array_equal(hsv[:, 0], jnp.zeros((3, 3), dtype))

    grad = jax.grad(lambda x: color_conversion.rgb_to_hsv(x).sum())(rgb)
    self.assertTrue(jnp.isfinite(grad).all())

  @chex.all_variants
  def test_vmap_roundtrip(self):
    images = generate_test_images(*TestImages.RAND_FLOATS_IN_RANGE.value)
    rgb_init = np.stack(images, axis=0)
    rgb_to_hsv = self.variant(jax.vmap(color_conversion.rgb_to_hsv))
    hsv_to_rgb = self.variant(jax.vmap(color_conversion.hsv_to_rgb))
    hsv = rgb_to_hsv(rgb_init)
    rgb_final = hsv_to_rgb(hsv)
    np.testing.assert_allclose(rgb_init, rgb_final, rtol=1e-3, atol=1e-3)

  def test_jit_roundtrip(self):
    images = generate_test_images(*TestImages.RAND_FLOATS_IN_RANGE.value)
    rgb_init = np.stack(images, axis=0)
    hsv = jax.jit(color_conversion.rgb_to_hsv)(rgb_init)
    rgb_final = jax.jit(color_conversion.hsv_to_rgb)(hsv)
    np.testing.assert_allclose(rgb_init, rgb_final, rtol=1e-3, atol=1e-3)

  @chex.all_variants
  @parameterized.named_parameters(
      ("black", 0, 0),
      ("gray", 0.000001, 0.999999),
      ("white", 1, 1),
  )
  def test_rgb_to_hsl_golden(self, minval, maxval):
    """Compare against colorsys.rgb_to_hls as a golden implementation."""
    key = jax.random.PRNGKey(0)
    for quantization in (None, 16, 2):
      key_rand_uni, key = jax.random.split(key)
      image_rgb = jax.random.uniform(
          key=key_rand_uni,
          shape=_FLAT_IMG_SHAPE,
          dtype=np.float32,
          minval=minval,
          maxval=maxval,
      )

      # Use quantization to probe the corners of the color cube.
      if quantization is not None:
        image_rgb = jnp.round(image_rgb * quantization) / quantization

      hsl_true = np.zeros_like(image_rgb)
      for i in range(image_rgb.shape[0]):
        h, l, s = colorsys.rgb_to_hls(*image_rgb[i, :])  # pyrefly: ignore[bad-argument-type]
        hsl_true[i, :] = [h, s, l]

      image_rgb = np.reshape(image_rgb, _IMG_SHAPE)
      hsl_true = np.reshape(hsl_true, _IMG_SHAPE)
      rgb_to_hsl = self.variant(color_conversion.rgb_to_hsl)
      np.testing.assert_allclose(
          rgb_to_hsl(image_rgb), hsl_true, atol=1E-5, rtol=1E-5)

  @chex.all_variants
  @parameterized.named_parameters(
      ("black", 0, 0.000001),
      ("white", 0.999999, 1),
  )
  def test_rgb_to_hsl_stable(self, minval, maxval):
    """rgb_to_hsl's output near the black+white corners should be in [0, 1]."""
    key_rand_uni = jax.random.PRNGKey(0)
    image_rgb = jax.random.uniform(
        key=key_rand_uni,
        shape=_FLAT_IMG_SHAPE,
        dtype=np.float32,
        minval=minval,
        maxval=maxval,
    )
    rgb_to_hsl = self.variant(color_conversion.rgb_to_hsl)
    hsl = rgb_to_hsl(image_rgb)
    self.assertTrue(jnp.all(jnp.isfinite(hsl)))
    self.assertLessEqual(jnp.max(hsl), 1.)
    self.assertGreaterEqual(jnp.min(hsl), 0.)

  @chex.all_variants
  def test_hsl_to_rgb_golden(self):
    """Compare against colorsys.rgb_to_hls as a golden implementation."""
    key = jax.random.PRNGKey(0)
    for quantization in _QUANTISATIONS:
      key_rand_uni, key = jax.random.split(key)
      image_hsl = (
          jax.random.uniform(key_rand_uni, _FLAT_IMG_SHAPE).astype(np.float32))

      # Use quantization to probe the corners of the color cube.
      if quantization is not None:
        image_hsl = jnp.round(image_hsl * quantization) / quantization

      rgb_true = np.zeros_like(image_hsl)
      for i in range(image_hsl.shape[0]):
        h, s, l = image_hsl[i, :]
        rgb_true[i, :] = colorsys.hls_to_rgb(h, l, s)  # pyrefly: ignore[bad-argument-type]

      rgb_true = np.reshape(rgb_true, _IMG_SHAPE)
      image_hsl = np.reshape(image_hsl, _IMG_SHAPE)
      hsl_to_rgb = self.variant(color_conversion.hsl_to_rgb)
      np.testing.assert_allclose(
          hsl_to_rgb(image_hsl), rgb_true, atol=1E-5, rtol=1E-5)

  @parameterized.product(
      conversion=("rgb_to_hsl", "hsl_to_rgb"),
      channel_axis=(0, 1, -2, -1),
      batched=(False, True),
      use_jit=(False, True),
  )
  def test_hsl_channel_axis(self, conversion, channel_axis, batched, use_jit):
    rgb = np.array([
        [[0., 0., 0.], [1., 1., 1.], [0.5, 0.5, 0.5], [1., 0., 0.]],
        [[0., 1., 0.], [0., 0., 1.], [0.2, 0.4, 0.7], [0.8, 0.3, 0.1]],
    ], dtype=np.float32)
    if batched:
      rgb = np.stack([rgb, rgb[::-1]])
    hsl = []
    for pixel in rgb.reshape(-1, 3):
      h, l, s = colorsys.rgb_to_hls(*map(float, pixel))
      hsl.append([h, s, l])
    hsl = np.asarray(hsl, dtype=np.float32).reshape(rgb.shape)
    image, expected = (rgb, hsl) if conversion == "rgb_to_hsl" else (hsl, rgb)
    image = jnp.asarray(np.moveaxis(image, -1, channel_axis))
    expected = np.moveaxis(expected, -1, channel_axis)
    convert = functools.partial(
        getattr(color_conversion, conversion), channel_axis=channel_axis)
    actual = (jax.jit(convert) if use_jit else convert)(image)
    self.assertEqual(actual.shape, image.shape)
    self.assertEqual(actual.dtype, image.dtype)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)

  @chex.all_variants
  def test_hsl_rgb_roundtrip(self):
    key = jax.random.PRNGKey(0)
    for quantization in _QUANTISATIONS:
      key_rand_uni, key = jax.random.split(key)
      image_rgb = jax.random.uniform(key_rand_uni, _IMG_SHAPE)

      # Use quantization to probe the corners of the color cube.
      if quantization is not None:
        image_rgb = jnp.round(image_rgb * quantization) / quantization

      rgb_to_hsl = self.variant(color_conversion.rgb_to_hsl)
      hsl_to_rgb = self.variant(color_conversion.hsl_to_rgb)
      np.testing.assert_allclose(
          image_rgb, hsl_to_rgb(rgb_to_hsl(image_rgb)), atol=1E-5, rtol=1E-5)

  @chex.all_variants
  @parameterized.product(
      test_images=[
          TestImages.RAND_FLOATS_IN_RANGE,
          TestImages.RAND_FLOATS_OUT_OF_RANGE,
          TestImages.ALL_ONES,
          TestImages.ALL_ZEROS,
      ],
      keep_dims=[True, False],
      channel_last=[True, False],
  )
  def test_grayscale(self, test_images, keep_dims, channel_last):
    channel_axis = -1 if channel_last else -3
    rgb_to_grayscale = self.variant(
        functools.partial(
            color_conversion.rgb_to_grayscale,
            keep_dims=keep_dims,
            channel_axis=channel_axis))
    for rgb in generate_test_images(*test_images.value):
      grayscale_tf = tf.image.rgb_to_grayscale(rgb).numpy()
      if not channel_last:
        rgb = rgb.swapaxes(-1, -3)  # pyrefly: ignore[bad-argument-type]
      grayscale_jax = rgb_to_grayscale(rgb)
      if not channel_last:
        grayscale_jax = grayscale_jax.swapaxes(-1, -3)
      if keep_dims:
        for i in range(_IMG_SHAPE[-1]):
          np.testing.assert_allclose(
              grayscale_jax[..., [i]], grayscale_tf, atol=1E-5, rtol=1E-5)
      else:
        np.testing.assert_allclose(
            grayscale_jax, grayscale_tf, atol=1E-5, rtol=1E-5)

  @chex.all_variants
  @parameterized.parameters(jnp.float16, jnp.bfloat16, jnp.float32)
  def test_greyscale_path_has_finite_lightness_gradients(self, dtype):
    def grey(level):
      return color_conversion.rgb_to_hsl(jnp.repeat(level[None], 3))

    reverse = self.variant(jax.jacrev(grey))
    forward = self.variant(jax.jacfwd(grey))
    rgb_jacobian = self.variant(jax.jacrev(color_conversion.rgb_to_hsl))
    grey = self.variant(grey)

    for level in (0.0, 0.25, 0.5, 1.0):
      x = jnp.array(level, dtype=dtype)
      np.testing.assert_array_equal(grey(x), np.array([0.0, 0.0, level]))
      np.testing.assert_allclose(reverse(x), [0.0, 0.0, 1.0], atol=1e-3)
      np.testing.assert_allclose(forward(x), [0.0, 0.0, 1.0], atol=1e-3)
      jacobian = rgb_jacobian(jnp.repeat(x[None], 3))
      self.assertTrue(np.isfinite(jacobian).all())
      # The existing achromatic hue/saturation branches are constants.
      np.testing.assert_array_equal(jacobian[:2], np.zeros((2, 3)))

  @chex.all_variants
  def test_mixed_image_values_and_gradients(self):
    image = jnp.array(
        [[[0.0, 0.0, 0.0], [0.2, 0.6, 0.9]], [[0.5, 0.5, 0.5], [0.8, 0.3, 0.1]]]
    )
    gradient = self.variant(
        jax.grad(lambda x: jnp.sum(color_conversion.rgb_to_hsl(x)))
    )
    expected = np.array([
        colorsys.rgb_to_hls(*pixel)
        for pixel in np.asarray(image).reshape(-1, 3)
    ])
    expected = expected[:, [0, 2, 1]].reshape(image.shape)

    np.testing.assert_allclose(
        self.variant(color_conversion.rgb_to_hsl)(image),
        expected,
        rtol=2e-6,
        atol=2e-7,
    )
    self.assertTrue(np.isfinite(gradient(image)).all())

  @chex.all_variants
  def test_chromatic_gradients_match_finite_differences(self):
    x = jnp.array([0.2, 0.6, 0.9])
    x64 = np.asarray(x, dtype=np.float64)
    numerical = np.zeros((3, 3))
    for index in range(3):
      delta = np.zeros(3)
      delta[index] = 1e-5
      upper = np.array(colorsys.rgb_to_hls(*(x64 + delta)))[[0, 2, 1]]
      lower = np.array(colorsys.rgb_to_hls(*(x64 - delta)))[[0, 2, 1]]
      numerical[:, index] = (upper - lower) / (2e-5)

    np.testing.assert_allclose(
        jax.jacrev(self.variant(color_conversion.rgb_to_hsl))(x),
        numerical,
        rtol=2e-5,
        atol=1e-6,
    )


if __name__ == "__main__":
  os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
  tf.test.main()
