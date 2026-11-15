// Generated from ONNX "/media/ray/data/maintainance/basic-RE/egr/models/bekko-a25m/model.onnx" by burn-onnx
extern crate alloc;
use burn::prelude::*;
use burn::nn::LayerNorm;
use burn::nn::LayerNormConfig;
use burn::nn::Linear;
use burn::nn::LinearConfig;
use burn::tensor::Bytes;
use burn_store::BurnpackStore;
use burn_store::ModuleSnapshot;


#[derive(Module, Debug)]
pub struct Submodule1 {
    constant95: burn::module::Param<Tensor<1, Int>>,
    constant96: burn::module::Param<Tensor<1>>,
    constant1: burn::module::Param<Tensor<2, Int>>,
    constant81: burn::module::Param<Tensor<2>>,
    layernormalization1: LayerNorm,
    linear1: Linear,
    constant119: burn::module::Param<Tensor<1, Int>>,
    constant113: burn::module::Param<Tensor<3>>,
    linear2: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule1 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let constant95: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::from_data(
                burn::tensor::TensorData::from([-1i64]),
                (device, burn::tensor::DType::I64),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant96: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant1: burn::module::Param<Tensor<2, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
                Int,
            >::zeros([256000, 384], (device, burn::tensor::DType::I8)),
            device.clone(),
            false,
            [256000, 384].into(),
        );
        let constant81: burn::module::Param<Tensor<2>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
            >::zeros([256000, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [256000, 1].into(),
        );
        let layernormalization1 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear1 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let constant119: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::from_data(
                burn::tensor::TensorData::from([-1i64]),
                (device, burn::tensor::DType::I64),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant113: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 32, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 32, 1].into(),
        );
        let linear2 = LinearConfig::new(384, 384).with_bias(false).init(device);
        Self {
            constant95,
            constant96,
            constant1,
            constant81,
            layernormalization1,
            linear1,
            constant119,
            constant113,
            linear2,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        input_ids: Tensor<2, Int>,
        attention_mask: Tensor<2, Int>,
    ) -> (Tensor<3>, Tensor<4>, Tensor<4>, Tensor<4>, Tensor<4>) {
        let shape1_out1: [i64; 2] = {
            let axes = &input_ids.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather1_out1 = shape1_out1[1] as i64;
        let range1_out1 = {
            let start = 0i64;
            let delta = 1i64;
            assert!(delta != 0);
            let n = (((gather1_out1 as i128 - start as i128) as f64) / delta as f64)
                .ceil()
                .max(0.0) as i64;
            Tensor::arange(0..n, &self.device)
                .cast(burn::tensor::DType::I64)
                .mul_scalar(delta)
                .add_scalar(start)
        };
        let unsqueeze1_out1: Tensor<2, Int> = range1_out1.unsqueeze_dims::<2>(&[0]);
        let shape2_out1: [i64; 2] = {
            let axes = &attention_mask.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather2_out1 = shape2_out1[0] as i64;
        let gather3_out1 = shape2_out1[1] as i64;
        let unsqueeze2_out1: Tensor<3, Int> = attention_mask.unsqueeze_dims::<3>(&[1]);
        let unsqueeze3_out1: Tensor<4, Int> = unsqueeze2_out1.unsqueeze_dims::<4>(&[2]);
        let unsqueeze4_out1 = [gather2_out1 as i64];
        let unsqueeze5_out1 = [gather3_out1 as i64];
        let unsqueeze6_out1 = [gather3_out1 as i64];
        let constant91_out1: [i64; 1] = [1i64];
        let concat1_out1: [i64; 4usize] = [
            &unsqueeze4_out1[..],
            &constant91_out1[..],
            &unsqueeze5_out1[..],
            &unsqueeze6_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape1_out1 = concat1_out1;
        let shape4_out1: [i64; 1] = [4i64];
        let constantofshape1_out1 = Tensor::<
            1,
            Int,
        >::from_data(
                burn::tensor::TensorData::from([1i64 as i64]),
                (&self.device, burn::tensor::DType::I64),
            )
            .reshape([1])
            .expand(shape4_out1);
        let constant95_out1 = self.constant95.val();
        let mul1_out1 = constantofshape1_out1.clone().mul(constant95_out1);
        let equal1_out1 = Tensor::<
            1,
            burn::tensor::Int,
        >::from_data(
                burn::tensor::TensorData::from(&reshape1_out1 as &[i64]),
                (&self.device, burn::tensor::DType::I64),
            )
            .equal(mul1_out1);
        let where1_out1 = Tensor::<
            1,
            burn::tensor::Int,
        >::from_data(
                burn::tensor::TensorData::from(&reshape1_out1 as &[i64]),
                (&self.device, burn::tensor::DType::I64),
            )
            .mask_where(equal1_out1, constantofshape1_out1);
        let expand1_out1 = {
            let onnx_shape: [i64; 4usize] = TryInto::<
                [i64; 4usize],
            >::try_into(where1_out1.to_data().convert::<i64>().as_slice().unwrap())
                .unwrap();
            let input_dims = unsqueeze3_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..4usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze3_out1.expand(shape)
        };
        let cast2_out1 = expand1_out1.float().cast(burn::tensor::DType::F32);
        let constant96_out1 = self.constant96.val();
        let sub1_out1 = (constant96_out1)
            .unsqueeze_dims(&[0isize, 1isize, 2isize])
            .sub(cast2_out1);
        let cast3_out1 = sub1_out1.clone().bool();
        let constant97_out1 = -340282350000000000000000000000000000000f32;
        let where2_out1 = sub1_out1.mask_fill(cast3_out1, constant97_out1);
        let shape5_out1: [i64; 4] = {
            let axes = &where2_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather4_out1 = shape5_out1[2] as i64;
        let range2_out1 = {
            let start = 0i64;
            let delta = 1i64;
            assert!(delta != 0);
            let n = (((gather4_out1 as i128 - start as i128) as f64) / delta as f64)
                .ceil()
                .max(0.0) as i64;
            Tensor::arange(0..n, &self.device)
                .cast(burn::tensor::DType::I64)
                .mul_scalar(delta)
                .add_scalar(start)
        };
        let unsqueeze7_out1: Tensor<2, Int> = range2_out1.unsqueeze_dims::<2>(&[0]);
        let transpose1_out1 = unsqueeze7_out1.clone().permute([1, 0]);
        let sub2_out1 = unsqueeze7_out1.sub(transpose1_out1);
        let abs1_out1 = sub2_out1.abs();
        let constant102_out1 = 64i64;
        let lessorequal1_out1 = abs1_out1.lower_equal_elem(constant102_out1);
        let unsqueeze8_out1: Tensor<3, Bool> = lessorequal1_out1
            .unsqueeze_dims::<3>(&[0]);
        let unsqueeze9_out1: Tensor<4, Bool> = unsqueeze8_out1.unsqueeze_dims::<4>(&[0]);
        let not1_out1 = unsqueeze9_out1.bool_not();
        let constant105_out1 = -340282350000000000000000000000000000000f32;
        let where3_out1 = where2_out1.clone().mask_fill(not1_out1, constant105_out1);
        let constant1_out1 = self.constant1.val();
        let gather5_out1 = {
            let axis_size = constant1_out1.dims()[0] as i64;
            let negative = input_ids.clone().clone().lower_elem(0i64);
            let corrected = input_ids.clone().clone() + axis_size;
            let indices = input_ids.clone().mask_where(negative, corrected);
            constant1_out1.take::<2, 3>(0, indices)
        };
        let cast9_out1 = gather5_out1.float().cast(burn::tensor::DType::F32);
        let constant81_out1 = self.constant81.val();
        let gather6_out1 = {
            let axis_size = constant81_out1.dims()[0] as i64;
            let negative = input_ids.clone().lower_elem(0i64);
            let corrected = input_ids.clone() + axis_size;
            let indices = input_ids.mask_where(negative, corrected);
            constant81_out1.take::<2, 3>(0, indices)
        };
        let mul2_out1 = cast9_out1.mul(gather6_out1);
        let layernormalization1_out1 = {
            let dtype = mul2_out1.dtype();
            self.layernormalization1
                .forward(mul2_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear1_out1 = self.linear1.forward(layernormalization1_out1.clone());
        let shape6_out1: [i64; 3] = {
            let axes = &layernormalization1_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather7_out1 = shape6_out1[0] as i64;
        let unsqueeze10_out1 = [gather7_out1 as i64];
        let constant112_out1: [i64; 1] = [64i64];
        let constant109_out1: [i64; 1] = [-1i64];
        let constant110_out1: [i64; 1] = [3i64];
        let constant111_out1: [i64; 1] = [6i64];
        let concat2_out1: [i64; 5usize] = [
            &unsqueeze10_out1[..],
            &constant109_out1[..],
            &constant110_out1[..],
            &constant111_out1[..],
            &constant112_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape2_out1 = linear1_out1.reshape(concat2_out1);
        let shape7_out1: [i64; 2] = {
            let axes = &unsqueeze1_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather8_out1 = shape7_out1[0] as i64;
        let unsqueeze11_out1 = [gather8_out1 as i64];
        let constant117_out1: [i64; 1] = [1i64];
        let constant116_out1: [i64; 1] = [-1i64];
        let concat3_out1: [i64; 3usize] = [
            &unsqueeze11_out1[..],
            &constant116_out1[..],
            &constant117_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape3_out1 = concat3_out1;
        let shape8_out1: [i64; 1] = [3i64];
        let constantofshape2_out1 = Tensor::<
            1,
            Int,
        >::from_data(
                burn::tensor::TensorData::from([1i64 as i64]),
                (&self.device, burn::tensor::DType::I64),
            )
            .reshape([1])
            .expand(shape8_out1);
        let constant119_out1 = self.constant119.val();
        let mul3_out1 = constantofshape2_out1.clone().mul(constant119_out1);
        let equal2_out1 = Tensor::<
            1,
            burn::tensor::Int,
        >::from_data(
                burn::tensor::TensorData::from(&reshape3_out1 as &[i64]),
                (&self.device, burn::tensor::DType::I64),
            )
            .equal(mul3_out1);
        let where4_out1 = Tensor::<
            1,
            burn::tensor::Int,
        >::from_data(
                burn::tensor::TensorData::from(&reshape3_out1 as &[i64]),
                (&self.device, burn::tensor::DType::I64),
            )
            .mask_where(equal2_out1, constantofshape2_out1);
        let constant113_out1 = self.constant113.val();
        let expand2_out1 = {
            let onnx_shape: [i64; 3usize] = TryInto::<
                [i64; 3usize],
            >::try_into(where4_out1.to_data().convert::<i64>().as_slice().unwrap())
                .unwrap();
            let input_dims = constant113_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..3usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            constant113_out1.expand(shape)
        };
        let unsqueeze12_out1: Tensor<3, Int> = unsqueeze1_out1.unsqueeze_dims::<3>(&[1]);
        let cast11_out1 = unsqueeze12_out1.float().cast(burn::tensor::DType::F32);
        let matmul2_out1 = expand2_out1.matmul(cast11_out1);
        let transpose2_out1 = matmul2_out1.permute([0, 2, 1]);
        let concat4_out1 = burn::tensor::Tensor::cat(
            [transpose2_out1.clone(), transpose2_out1].into(),
            2,
        );
        let cos1_out1 = concat4_out1.clone().cos();
        let sin1_out1 = concat4_out1.sin();
        let transpose3_out1 = reshape2_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose3_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split1_out1, split1_out2, split1_out3] = split_tensors.try_into().unwrap();
        let squeeze1_out1 = split1_out1.squeeze_dims::<4>(&[2]);
        let squeeze2_out1 = split1_out2.squeeze_dims::<4>(&[2]);
        let squeeze3_out1 = split1_out3.squeeze_dims::<4>(&[2]);
        let unsqueeze13_out1: Tensor<4> = cos1_out1.unsqueeze_dims::<4>(&[1]);
        let unsqueeze14_out1: Tensor<4> = sin1_out1.unsqueeze_dims::<4>(&[1]);
        let mul6_out1 = squeeze1_out1.clone().mul(unsqueeze13_out1.clone());
        let shape9_out1: [i64; 4] = {
            let axes = &squeeze1_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather9_out1 = shape9_out1[3] as i64;
        let constant130_out1 = 2i64;
        let div1_out1 = gather9_out1 / constant130_out1;
        let unsqueeze15_out1 = [div1_out1 as i64];
        let slice1_out1 = squeeze1_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze15_out1[0]]);
        let unsqueeze16_out1 = [div1_out1 as i64];
        let slice2_out1 = squeeze1_out1
            .slice(s![.., .., .., unsqueeze16_out1[0]..9223372036854775807]);
        let neg1_out1 = slice2_out1.neg();
        let concat5_out1 = burn::tensor::Tensor::cat([neg1_out1, slice1_out1].into(), 3);
        let mul7_out1 = concat5_out1.mul(unsqueeze14_out1.clone());
        let add1_out1 = mul6_out1.add(mul7_out1);
        let mul8_out1 = squeeze2_out1.clone().mul(unsqueeze13_out1.clone());
        let shape10_out1: [i64; 4] = {
            let axes = &squeeze2_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather10_out1 = shape10_out1[3] as i64;
        let constant140_out1 = 2i64;
        let div2_out1 = gather10_out1 / constant140_out1;
        let unsqueeze17_out1 = [div2_out1 as i64];
        let slice3_out1 = squeeze2_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze17_out1[0]]);
        let unsqueeze18_out1 = [div2_out1 as i64];
        let slice4_out1 = squeeze2_out1
            .slice(s![.., .., .., unsqueeze18_out1[0]..9223372036854775807]);
        let neg2_out1 = slice4_out1.neg();
        let concat6_out1 = burn::tensor::Tensor::cat([neg2_out1, slice3_out1].into(), 3);
        let mul9_out1 = concat6_out1.mul(unsqueeze14_out1.clone());
        let add2_out1 = mul8_out1.add(mul9_out1);
        let (matmul4_out1,) = {
            let q = add1_out1;
            let k = add2_out1;
            let v = squeeze3_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where2_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul4_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul4_out1 = {
                let dims = matmul4_out1.dims();
                matmul4_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul4_out1,)
        };
        let transpose5_out1 = matmul4_out1.permute([0, 2, 1, 3]);
        let unsqueeze19_out1 = [gather7_out1 as i64];
        let constant152_out1: [i64; 1] = [384i64];
        let constant151_out1: [i64; 1] = [-1i64];
        let concat7_out1: [i64; 3usize] = [
            &unsqueeze19_out1[..],
            &constant151_out1[..],
            &constant152_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape4_out1 = transpose5_out1.reshape(concat7_out1);
        let linear2_out1 = self.linear2.forward(reshape4_out1);
        let add4_out1 = layernormalization1_out1.add(linear2_out1);
        (add4_out1, unsqueeze13_out1, unsqueeze14_out1, where3_out1, where2_out1)
    }
}
#[derive(Module, Debug)]
pub struct Submodule2 {
    layernormalization2: LayerNorm,
    linear3: Linear,
    constant160: burn::module::Param<Tensor<1>>,
    constant161: burn::module::Param<Tensor<1>>,
    constant162: burn::module::Param<Tensor<1>>,
    linear4: Linear,
    layernormalization3: LayerNorm,
    linear5: Linear,
    linear6: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule2 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization2 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear3 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant160: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant161: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant162: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear4 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization3 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear5 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let linear6 = LinearConfig::new(384, 384).with_bias(false).init(device);
        Self {
            layernormalization2,
            linear3,
            constant160,
            constant161,
            constant162,
            linear4,
            layernormalization3,
            linear5,
            linear6,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add4_out1: Tensor<3>,
        unsqueeze13_out1: Tensor<4>,
        unsqueeze14_out1: Tensor<4>,
        where3_out1: Tensor<4>,
    ) -> Tensor<3> {
        let layernormalization2_out1 = {
            let dtype = add4_out1.clone().dtype();
            self.layernormalization2
                .forward(add4_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear3_out1 = self.linear3.forward(layernormalization2_out1);
        let shape11_out1: [i64; 3] = {
            let axes = &linear3_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant154_out1: [i64; 1] = [-1i64];
        let gather11_out1: [i64; 1usize] = constant154_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape11_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape11_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant156_out1: [i64; 1] = [1i64];
        let add5_out1 = {
            let __lhs = gather11_out1;
            let __rhs = constant156_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant157_out1: [i64; 1] = [2i64];
        let div3_out1 = {
            let __lhs = add5_out1;
            let __rhs = constant157_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice5_out1 = linear3_out1.clone().slice(s![.., .., 0..div3_out1[0]]);
        let constant159_out1: [i64; 1] = [2i64];
        let mul12_out1 = {
            let __lhs = div3_out1;
            let __rhs = constant159_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice6_out1 = linear3_out1.slice(s![.., .., div3_out1[0]..mul12_out1[0]]);
        let constant160_out1 = self.constant160.val();
        let div4_out1 = slice5_out1
            .clone()
            .div((constant160_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf1_out1 = div4_out1.erf();
        let constant161_out1 = self.constant161.val();
        let add6_out1 = erf1_out1
            .add((constant161_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul13_out1 = slice5_out1.mul(add6_out1);
        let constant162_out1 = self.constant162.val();
        let mul14_out1 = mul13_out1
            .mul((constant162_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul15_out1 = mul14_out1.mul(slice6_out1);
        let linear4_out1 = self.linear4.forward(mul15_out1);
        let add7_out1 = add4_out1.add(linear4_out1);
        let layernormalization3_out1 = {
            let dtype = add7_out1.clone().dtype();
            self.layernormalization3
                .forward(add7_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear5_out1 = self.linear5.forward(layernormalization3_out1.clone());
        let shape12_out1: [i64; 3] = {
            let axes = &layernormalization3_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather12_out1 = shape12_out1[0] as i64;
        let unsqueeze20_out1 = [gather12_out1 as i64];
        let constant169_out1: [i64; 1] = [64i64];
        let constant166_out1: [i64; 1] = [-1i64];
        let constant167_out1: [i64; 1] = [3i64];
        let constant168_out1: [i64; 1] = [6i64];
        let concat8_out1: [i64; 5usize] = [
            &unsqueeze20_out1[..],
            &constant166_out1[..],
            &constant167_out1[..],
            &constant168_out1[..],
            &constant169_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape5_out1 = linear5_out1.reshape(concat8_out1);
        let transpose6_out1 = reshape5_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose6_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split2_out1, split2_out2, split2_out3] = split_tensors.try_into().unwrap();
        let squeeze4_out1 = split2_out1.squeeze_dims::<4>(&[2]);
        let squeeze5_out1 = split2_out2.squeeze_dims::<4>(&[2]);
        let squeeze6_out1 = split2_out3.squeeze_dims::<4>(&[2]);
        let mul16_out1 = squeeze4_out1.clone().mul(unsqueeze13_out1.clone());
        let shape13_out1: [i64; 4] = {
            let axes = &squeeze4_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather13_out1 = shape13_out1[3] as i64;
        let constant175_out1 = 2i64;
        let div5_out1 = gather13_out1 / constant175_out1;
        let unsqueeze21_out1 = [div5_out1 as i64];
        let slice7_out1 = squeeze4_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze21_out1[0]]);
        let unsqueeze22_out1 = [div5_out1 as i64];
        let slice8_out1 = squeeze4_out1
            .slice(s![.., .., .., unsqueeze22_out1[0]..9223372036854775807]);
        let neg3_out1 = slice8_out1.neg();
        let concat9_out1 = burn::tensor::Tensor::cat([neg3_out1, slice7_out1].into(), 3);
        let mul17_out1 = concat9_out1.mul(unsqueeze14_out1.clone());
        let add8_out1 = mul16_out1.add(mul17_out1);
        let mul18_out1 = squeeze5_out1.clone().mul(unsqueeze13_out1);
        let shape14_out1: [i64; 4] = {
            let axes = &squeeze5_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather14_out1 = shape14_out1[3] as i64;
        let constant185_out1 = 2i64;
        let div6_out1 = gather14_out1 / constant185_out1;
        let unsqueeze23_out1 = [div6_out1 as i64];
        let slice9_out1 = squeeze5_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze23_out1[0]]);
        let unsqueeze24_out1 = [div6_out1 as i64];
        let slice10_out1 = squeeze5_out1
            .slice(s![.., .., .., unsqueeze24_out1[0]..9223372036854775807]);
        let neg4_out1 = slice10_out1.neg();
        let concat10_out1 = burn::tensor::Tensor::cat(
            [neg4_out1, slice9_out1].into(),
            3,
        );
        let mul19_out1 = concat10_out1.mul(unsqueeze14_out1);
        let add9_out1 = mul18_out1.add(mul19_out1);
        let (matmul10_out1,) = {
            let q = add8_out1;
            let k = add9_out1;
            let v = squeeze6_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1;
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul10_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul10_out1 = {
                let dims = matmul10_out1.dims();
                matmul10_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul10_out1,)
        };
        let transpose8_out1 = matmul10_out1.permute([0, 2, 1, 3]);
        let unsqueeze25_out1 = [gather12_out1 as i64];
        let constant197_out1: [i64; 1] = [384i64];
        let constant196_out1: [i64; 1] = [-1i64];
        let concat11_out1: [i64; 3usize] = [
            &unsqueeze25_out1[..],
            &constant196_out1[..],
            &constant197_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape6_out1 = transpose8_out1.reshape(concat11_out1);
        let linear6_out1 = self.linear6.forward(reshape6_out1);
        let add11_out1 = add7_out1.add(linear6_out1);
        add11_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule3 {
    layernormalization4: LayerNorm,
    linear7: Linear,
    constant205: burn::module::Param<Tensor<1>>,
    constant206: burn::module::Param<Tensor<1>>,
    constant207: burn::module::Param<Tensor<1>>,
    linear8: Linear,
    layernormalization5: LayerNorm,
    linear9: Linear,
    linear10: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule3 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization4 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear7 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant205: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant206: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant207: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear8 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization5 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear9 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let linear10 = LinearConfig::new(384, 384).with_bias(false).init(device);
        Self {
            layernormalization4,
            linear7,
            constant205,
            constant206,
            constant207,
            linear8,
            layernormalization5,
            linear9,
            linear10,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add11_out1: Tensor<3>,
        unsqueeze13_out1: Tensor<4>,
        unsqueeze14_out1: Tensor<4>,
        where3_out1: Tensor<4>,
    ) -> Tensor<3> {
        let layernormalization4_out1 = {
            let dtype = add11_out1.clone().dtype();
            self.layernormalization4
                .forward(add11_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear7_out1 = self.linear7.forward(layernormalization4_out1);
        let shape15_out1: [i64; 3] = {
            let axes = &linear7_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant199_out1: [i64; 1] = [-1i64];
        let gather15_out1: [i64; 1usize] = constant199_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape15_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape15_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant201_out1: [i64; 1] = [1i64];
        let add12_out1 = {
            let __lhs = gather15_out1;
            let __rhs = constant201_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant202_out1: [i64; 1] = [2i64];
        let div7_out1 = {
            let __lhs = add12_out1;
            let __rhs = constant202_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice11_out1 = linear7_out1.clone().slice(s![.., .., 0..div7_out1[0]]);
        let constant204_out1: [i64; 1] = [2i64];
        let mul22_out1 = {
            let __lhs = div7_out1;
            let __rhs = constant204_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice12_out1 = linear7_out1.slice(s![.., .., div7_out1[0]..mul22_out1[0]]);
        let constant205_out1 = self.constant205.val();
        let div8_out1 = slice11_out1
            .clone()
            .div((constant205_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf2_out1 = div8_out1.erf();
        let constant206_out1 = self.constant206.val();
        let add13_out1 = erf2_out1
            .add((constant206_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul23_out1 = slice11_out1.mul(add13_out1);
        let constant207_out1 = self.constant207.val();
        let mul24_out1 = mul23_out1
            .mul((constant207_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul25_out1 = mul24_out1.mul(slice12_out1);
        let linear8_out1 = self.linear8.forward(mul25_out1);
        let add14_out1 = add11_out1.add(linear8_out1);
        let layernormalization5_out1 = {
            let dtype = add14_out1.clone().dtype();
            self.layernormalization5
                .forward(add14_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear9_out1 = self.linear9.forward(layernormalization5_out1.clone());
        let shape16_out1: [i64; 3] = {
            let axes = &layernormalization5_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather16_out1 = shape16_out1[0] as i64;
        let unsqueeze26_out1 = [gather16_out1 as i64];
        let constant214_out1: [i64; 1] = [64i64];
        let constant211_out1: [i64; 1] = [-1i64];
        let constant212_out1: [i64; 1] = [3i64];
        let constant213_out1: [i64; 1] = [6i64];
        let concat12_out1: [i64; 5usize] = [
            &unsqueeze26_out1[..],
            &constant211_out1[..],
            &constant212_out1[..],
            &constant213_out1[..],
            &constant214_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape7_out1 = linear9_out1.reshape(concat12_out1);
        let transpose9_out1 = reshape7_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose9_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split3_out1, split3_out2, split3_out3] = split_tensors.try_into().unwrap();
        let squeeze7_out1 = split3_out1.squeeze_dims::<4>(&[2]);
        let squeeze8_out1 = split3_out2.squeeze_dims::<4>(&[2]);
        let squeeze9_out1 = split3_out3.squeeze_dims::<4>(&[2]);
        let mul26_out1 = squeeze7_out1.clone().mul(unsqueeze13_out1.clone());
        let shape17_out1: [i64; 4] = {
            let axes = &squeeze7_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather17_out1 = shape17_out1[3] as i64;
        let constant220_out1 = 2i64;
        let div9_out1 = gather17_out1 / constant220_out1;
        let unsqueeze27_out1 = [div9_out1 as i64];
        let slice13_out1 = squeeze7_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze27_out1[0]]);
        let unsqueeze28_out1 = [div9_out1 as i64];
        let slice14_out1 = squeeze7_out1
            .slice(s![.., .., .., unsqueeze28_out1[0]..9223372036854775807]);
        let neg5_out1 = slice14_out1.neg();
        let concat13_out1 = burn::tensor::Tensor::cat(
            [neg5_out1, slice13_out1].into(),
            3,
        );
        let mul27_out1 = concat13_out1.mul(unsqueeze14_out1.clone());
        let add15_out1 = mul26_out1.add(mul27_out1);
        let mul28_out1 = squeeze8_out1.clone().mul(unsqueeze13_out1);
        let shape18_out1: [i64; 4] = {
            let axes = &squeeze8_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather18_out1 = shape18_out1[3] as i64;
        let constant230_out1 = 2i64;
        let div10_out1 = gather18_out1 / constant230_out1;
        let unsqueeze29_out1 = [div10_out1 as i64];
        let slice15_out1 = squeeze8_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze29_out1[0]]);
        let unsqueeze30_out1 = [div10_out1 as i64];
        let slice16_out1 = squeeze8_out1
            .slice(s![.., .., .., unsqueeze30_out1[0]..9223372036854775807]);
        let neg6_out1 = slice16_out1.neg();
        let concat14_out1 = burn::tensor::Tensor::cat(
            [neg6_out1, slice15_out1].into(),
            3,
        );
        let mul29_out1 = concat14_out1.mul(unsqueeze14_out1);
        let add16_out1 = mul28_out1.add(mul29_out1);
        let (matmul16_out1,) = {
            let q = add15_out1;
            let k = add16_out1;
            let v = squeeze9_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1;
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul16_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul16_out1 = {
                let dims = matmul16_out1.dims();
                matmul16_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul16_out1,)
        };
        let transpose11_out1 = matmul16_out1.permute([0, 2, 1, 3]);
        let unsqueeze31_out1 = [gather16_out1 as i64];
        let constant242_out1: [i64; 1] = [384i64];
        let constant241_out1: [i64; 1] = [-1i64];
        let concat15_out1: [i64; 3usize] = [
            &unsqueeze31_out1[..],
            &constant241_out1[..],
            &constant242_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape8_out1 = transpose11_out1.reshape(concat15_out1);
        let linear10_out1 = self.linear10.forward(reshape8_out1);
        let add18_out1 = add14_out1.add(linear10_out1);
        add18_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule4 {
    layernormalization6: LayerNorm,
    linear11: Linear,
    constant250: burn::module::Param<Tensor<1>>,
    constant251: burn::module::Param<Tensor<1>>,
    constant252: burn::module::Param<Tensor<1>>,
    linear12: Linear,
    layernormalization7: LayerNorm,
    linear13: Linear,
    linear14: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule4 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization6 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear11 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant250: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant251: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant252: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear12 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization7 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear13 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let linear14 = LinearConfig::new(384, 384).with_bias(false).init(device);
        Self {
            layernormalization6,
            linear11,
            constant250,
            constant251,
            constant252,
            linear12,
            layernormalization7,
            linear13,
            linear14,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add18_out1: Tensor<3>,
        unsqueeze13_out1: Tensor<4>,
        unsqueeze14_out1: Tensor<4>,
        where2_out1: Tensor<4>,
    ) -> Tensor<3> {
        let layernormalization6_out1 = {
            let dtype = add18_out1.clone().dtype();
            self.layernormalization6
                .forward(add18_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear11_out1 = self.linear11.forward(layernormalization6_out1);
        let shape19_out1: [i64; 3] = {
            let axes = &linear11_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant244_out1: [i64; 1] = [-1i64];
        let gather19_out1: [i64; 1usize] = constant244_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape19_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape19_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant246_out1: [i64; 1] = [1i64];
        let add19_out1 = {
            let __lhs = gather19_out1;
            let __rhs = constant246_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant247_out1: [i64; 1] = [2i64];
        let div11_out1 = {
            let __lhs = add19_out1;
            let __rhs = constant247_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice17_out1 = linear11_out1.clone().slice(s![.., .., 0..div11_out1[0]]);
        let constant249_out1: [i64; 1] = [2i64];
        let mul32_out1 = {
            let __lhs = div11_out1;
            let __rhs = constant249_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice18_out1 = linear11_out1.slice(s![.., .., div11_out1[0]..mul32_out1[0]]);
        let constant250_out1 = self.constant250.val();
        let div12_out1 = slice17_out1
            .clone()
            .div((constant250_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf3_out1 = div12_out1.erf();
        let constant251_out1 = self.constant251.val();
        let add20_out1 = erf3_out1
            .add((constant251_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul33_out1 = slice17_out1.mul(add20_out1);
        let constant252_out1 = self.constant252.val();
        let mul34_out1 = mul33_out1
            .mul((constant252_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul35_out1 = mul34_out1.mul(slice18_out1);
        let linear12_out1 = self.linear12.forward(mul35_out1);
        let add21_out1 = add18_out1.add(linear12_out1);
        let layernormalization7_out1 = {
            let dtype = add21_out1.clone().dtype();
            self.layernormalization7
                .forward(add21_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear13_out1 = self.linear13.forward(layernormalization7_out1.clone());
        let shape20_out1: [i64; 3] = {
            let axes = &layernormalization7_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather20_out1 = shape20_out1[0] as i64;
        let unsqueeze32_out1 = [gather20_out1 as i64];
        let constant259_out1: [i64; 1] = [64i64];
        let constant256_out1: [i64; 1] = [-1i64];
        let constant257_out1: [i64; 1] = [3i64];
        let constant258_out1: [i64; 1] = [6i64];
        let concat16_out1: [i64; 5usize] = [
            &unsqueeze32_out1[..],
            &constant256_out1[..],
            &constant257_out1[..],
            &constant258_out1[..],
            &constant259_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape9_out1 = linear13_out1.reshape(concat16_out1);
        let transpose12_out1 = reshape9_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose12_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split4_out1, split4_out2, split4_out3] = split_tensors.try_into().unwrap();
        let squeeze10_out1 = split4_out1.squeeze_dims::<4>(&[2]);
        let squeeze11_out1 = split4_out2.squeeze_dims::<4>(&[2]);
        let squeeze12_out1 = split4_out3.squeeze_dims::<4>(&[2]);
        let mul36_out1 = squeeze10_out1.clone().mul(unsqueeze13_out1.clone());
        let shape21_out1: [i64; 4] = {
            let axes = &squeeze10_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather21_out1 = shape21_out1[3] as i64;
        let constant265_out1 = 2i64;
        let div13_out1 = gather21_out1 / constant265_out1;
        let unsqueeze33_out1 = [div13_out1 as i64];
        let slice19_out1 = squeeze10_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze33_out1[0]]);
        let unsqueeze34_out1 = [div13_out1 as i64];
        let slice20_out1 = squeeze10_out1
            .slice(s![.., .., .., unsqueeze34_out1[0]..9223372036854775807]);
        let neg7_out1 = slice20_out1.neg();
        let concat17_out1 = burn::tensor::Tensor::cat(
            [neg7_out1, slice19_out1].into(),
            3,
        );
        let mul37_out1 = concat17_out1.mul(unsqueeze14_out1.clone());
        let add22_out1 = mul36_out1.add(mul37_out1);
        let mul38_out1 = squeeze11_out1.clone().mul(unsqueeze13_out1);
        let shape22_out1: [i64; 4] = {
            let axes = &squeeze11_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather22_out1 = shape22_out1[3] as i64;
        let constant275_out1 = 2i64;
        let div14_out1 = gather22_out1 / constant275_out1;
        let unsqueeze35_out1 = [div14_out1 as i64];
        let slice21_out1 = squeeze11_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze35_out1[0]]);
        let unsqueeze36_out1 = [div14_out1 as i64];
        let slice22_out1 = squeeze11_out1
            .slice(s![.., .., .., unsqueeze36_out1[0]..9223372036854775807]);
        let neg8_out1 = slice22_out1.neg();
        let concat18_out1 = burn::tensor::Tensor::cat(
            [neg8_out1, slice21_out1].into(),
            3,
        );
        let mul39_out1 = concat18_out1.mul(unsqueeze14_out1);
        let add23_out1 = mul38_out1.add(mul39_out1);
        let (matmul22_out1,) = {
            let q = add22_out1;
            let k = add23_out1;
            let v = squeeze12_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where2_out1;
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul22_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul22_out1 = {
                let dims = matmul22_out1.dims();
                matmul22_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul22_out1,)
        };
        let transpose14_out1 = matmul22_out1.permute([0, 2, 1, 3]);
        let unsqueeze37_out1 = [gather20_out1 as i64];
        let constant287_out1: [i64; 1] = [384i64];
        let constant286_out1: [i64; 1] = [-1i64];
        let concat19_out1: [i64; 3usize] = [
            &unsqueeze37_out1[..],
            &constant286_out1[..],
            &constant287_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape10_out1 = transpose14_out1.reshape(concat19_out1);
        let linear14_out1 = self.linear14.forward(reshape10_out1);
        let add25_out1 = add21_out1.add(linear14_out1);
        add25_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule5 {
    layernormalization8: LayerNorm,
    linear15: Linear,
    constant295: burn::module::Param<Tensor<1>>,
    constant296: burn::module::Param<Tensor<1>>,
    constant297: burn::module::Param<Tensor<1>>,
    linear16: Linear,
    layernormalization9: LayerNorm,
    linear17: Linear,
    linear18: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule5 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization8 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear15 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant295: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant296: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant297: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear16 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization9 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear17 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let linear18 = LinearConfig::new(384, 384).with_bias(false).init(device);
        Self {
            layernormalization8,
            linear15,
            constant295,
            constant296,
            constant297,
            linear16,
            layernormalization9,
            linear17,
            linear18,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add25_out1: Tensor<3>,
        unsqueeze13_out1: Tensor<4>,
        unsqueeze14_out1: Tensor<4>,
        where3_out1: Tensor<4>,
    ) -> Tensor<3> {
        let layernormalization8_out1 = {
            let dtype = add25_out1.clone().dtype();
            self.layernormalization8
                .forward(add25_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear15_out1 = self.linear15.forward(layernormalization8_out1);
        let shape23_out1: [i64; 3] = {
            let axes = &linear15_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant289_out1: [i64; 1] = [-1i64];
        let gather23_out1: [i64; 1usize] = constant289_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape23_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape23_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant291_out1: [i64; 1] = [1i64];
        let add26_out1 = {
            let __lhs = gather23_out1;
            let __rhs = constant291_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant292_out1: [i64; 1] = [2i64];
        let div15_out1 = {
            let __lhs = add26_out1;
            let __rhs = constant292_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice23_out1 = linear15_out1.clone().slice(s![.., .., 0..div15_out1[0]]);
        let constant294_out1: [i64; 1] = [2i64];
        let mul42_out1 = {
            let __lhs = div15_out1;
            let __rhs = constant294_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice24_out1 = linear15_out1.slice(s![.., .., div15_out1[0]..mul42_out1[0]]);
        let constant295_out1 = self.constant295.val();
        let div16_out1 = slice23_out1
            .clone()
            .div((constant295_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf4_out1 = div16_out1.erf();
        let constant296_out1 = self.constant296.val();
        let add27_out1 = erf4_out1
            .add((constant296_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul43_out1 = slice23_out1.mul(add27_out1);
        let constant297_out1 = self.constant297.val();
        let mul44_out1 = mul43_out1
            .mul((constant297_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul45_out1 = mul44_out1.mul(slice24_out1);
        let linear16_out1 = self.linear16.forward(mul45_out1);
        let add28_out1 = add25_out1.add(linear16_out1);
        let layernormalization9_out1 = {
            let dtype = add28_out1.clone().dtype();
            self.layernormalization9
                .forward(add28_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear17_out1 = self.linear17.forward(layernormalization9_out1.clone());
        let shape24_out1: [i64; 3] = {
            let axes = &layernormalization9_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather24_out1 = shape24_out1[0] as i64;
        let unsqueeze38_out1 = [gather24_out1 as i64];
        let constant304_out1: [i64; 1] = [64i64];
        let constant301_out1: [i64; 1] = [-1i64];
        let constant302_out1: [i64; 1] = [3i64];
        let constant303_out1: [i64; 1] = [6i64];
        let concat20_out1: [i64; 5usize] = [
            &unsqueeze38_out1[..],
            &constant301_out1[..],
            &constant302_out1[..],
            &constant303_out1[..],
            &constant304_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape11_out1 = linear17_out1.reshape(concat20_out1);
        let transpose15_out1 = reshape11_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose15_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split5_out1, split5_out2, split5_out3] = split_tensors.try_into().unwrap();
        let squeeze13_out1 = split5_out1.squeeze_dims::<4>(&[2]);
        let squeeze14_out1 = split5_out2.squeeze_dims::<4>(&[2]);
        let squeeze15_out1 = split5_out3.squeeze_dims::<4>(&[2]);
        let mul46_out1 = squeeze13_out1.clone().mul(unsqueeze13_out1.clone());
        let shape25_out1: [i64; 4] = {
            let axes = &squeeze13_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather25_out1 = shape25_out1[3] as i64;
        let constant310_out1 = 2i64;
        let div17_out1 = gather25_out1 / constant310_out1;
        let unsqueeze39_out1 = [div17_out1 as i64];
        let slice25_out1 = squeeze13_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze39_out1[0]]);
        let unsqueeze40_out1 = [div17_out1 as i64];
        let slice26_out1 = squeeze13_out1
            .slice(s![.., .., .., unsqueeze40_out1[0]..9223372036854775807]);
        let neg9_out1 = slice26_out1.neg();
        let concat21_out1 = burn::tensor::Tensor::cat(
            [neg9_out1, slice25_out1].into(),
            3,
        );
        let mul47_out1 = concat21_out1.mul(unsqueeze14_out1.clone());
        let add29_out1 = mul46_out1.add(mul47_out1);
        let mul48_out1 = squeeze14_out1.clone().mul(unsqueeze13_out1);
        let shape26_out1: [i64; 4] = {
            let axes = &squeeze14_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather26_out1 = shape26_out1[3] as i64;
        let constant320_out1 = 2i64;
        let div18_out1 = gather26_out1 / constant320_out1;
        let unsqueeze41_out1 = [div18_out1 as i64];
        let slice27_out1 = squeeze14_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze41_out1[0]]);
        let unsqueeze42_out1 = [div18_out1 as i64];
        let slice28_out1 = squeeze14_out1
            .slice(s![.., .., .., unsqueeze42_out1[0]..9223372036854775807]);
        let neg10_out1 = slice28_out1.neg();
        let concat22_out1 = burn::tensor::Tensor::cat(
            [neg10_out1, slice27_out1].into(),
            3,
        );
        let mul49_out1 = concat22_out1.mul(unsqueeze14_out1);
        let add30_out1 = mul48_out1.add(mul49_out1);
        let (matmul28_out1,) = {
            let q = add29_out1;
            let k = add30_out1;
            let v = squeeze15_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1;
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul28_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul28_out1 = {
                let dims = matmul28_out1.dims();
                matmul28_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul28_out1,)
        };
        let transpose17_out1 = matmul28_out1.permute([0, 2, 1, 3]);
        let unsqueeze43_out1 = [gather24_out1 as i64];
        let constant332_out1: [i64; 1] = [384i64];
        let constant331_out1: [i64; 1] = [-1i64];
        let concat23_out1: [i64; 3usize] = [
            &unsqueeze43_out1[..],
            &constant331_out1[..],
            &constant332_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape12_out1 = transpose17_out1.reshape(concat23_out1);
        let linear18_out1 = self.linear18.forward(reshape12_out1);
        let add32_out1 = add28_out1.add(linear18_out1);
        add32_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule6 {
    layernormalization10: LayerNorm,
    linear19: Linear,
    constant340: burn::module::Param<Tensor<1>>,
    constant341: burn::module::Param<Tensor<1>>,
    constant342: burn::module::Param<Tensor<1>>,
    linear20: Linear,
    layernormalization11: LayerNorm,
    linear21: Linear,
    linear22: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule6 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization10 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear19 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant340: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant341: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant342: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear20 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization11 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear21 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let linear22 = LinearConfig::new(384, 384).with_bias(false).init(device);
        Self {
            layernormalization10,
            linear19,
            constant340,
            constant341,
            constant342,
            linear20,
            layernormalization11,
            linear21,
            linear22,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add32_out1: Tensor<3>,
        unsqueeze13_out1: Tensor<4>,
        unsqueeze14_out1: Tensor<4>,
        where3_out1: Tensor<4>,
    ) -> Tensor<3> {
        let layernormalization10_out1 = {
            let dtype = add32_out1.clone().dtype();
            self.layernormalization10
                .forward(add32_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear19_out1 = self.linear19.forward(layernormalization10_out1);
        let shape27_out1: [i64; 3] = {
            let axes = &linear19_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant334_out1: [i64; 1] = [-1i64];
        let gather27_out1: [i64; 1usize] = constant334_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape27_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape27_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant336_out1: [i64; 1] = [1i64];
        let add33_out1 = {
            let __lhs = gather27_out1;
            let __rhs = constant336_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant337_out1: [i64; 1] = [2i64];
        let div19_out1 = {
            let __lhs = add33_out1;
            let __rhs = constant337_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice29_out1 = linear19_out1.clone().slice(s![.., .., 0..div19_out1[0]]);
        let constant339_out1: [i64; 1] = [2i64];
        let mul52_out1 = {
            let __lhs = div19_out1;
            let __rhs = constant339_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice30_out1 = linear19_out1.slice(s![.., .., div19_out1[0]..mul52_out1[0]]);
        let constant340_out1 = self.constant340.val();
        let div20_out1 = slice29_out1
            .clone()
            .div((constant340_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf5_out1 = div20_out1.erf();
        let constant341_out1 = self.constant341.val();
        let add34_out1 = erf5_out1
            .add((constant341_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul53_out1 = slice29_out1.mul(add34_out1);
        let constant342_out1 = self.constant342.val();
        let mul54_out1 = mul53_out1
            .mul((constant342_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul55_out1 = mul54_out1.mul(slice30_out1);
        let linear20_out1 = self.linear20.forward(mul55_out1);
        let add35_out1 = add32_out1.add(linear20_out1);
        let layernormalization11_out1 = {
            let dtype = add35_out1.clone().dtype();
            self.layernormalization11
                .forward(add35_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear21_out1 = self.linear21.forward(layernormalization11_out1.clone());
        let shape28_out1: [i64; 3] = {
            let axes = &layernormalization11_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather28_out1 = shape28_out1[0] as i64;
        let unsqueeze44_out1 = [gather28_out1 as i64];
        let constant349_out1: [i64; 1] = [64i64];
        let constant346_out1: [i64; 1] = [-1i64];
        let constant347_out1: [i64; 1] = [3i64];
        let constant348_out1: [i64; 1] = [6i64];
        let concat24_out1: [i64; 5usize] = [
            &unsqueeze44_out1[..],
            &constant346_out1[..],
            &constant347_out1[..],
            &constant348_out1[..],
            &constant349_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape13_out1 = linear21_out1.reshape(concat24_out1);
        let transpose18_out1 = reshape13_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose18_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split6_out1, split6_out2, split6_out3] = split_tensors.try_into().unwrap();
        let squeeze16_out1 = split6_out1.squeeze_dims::<4>(&[2]);
        let squeeze17_out1 = split6_out2.squeeze_dims::<4>(&[2]);
        let squeeze18_out1 = split6_out3.squeeze_dims::<4>(&[2]);
        let mul56_out1 = squeeze16_out1.clone().mul(unsqueeze13_out1.clone());
        let shape29_out1: [i64; 4] = {
            let axes = &squeeze16_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather29_out1 = shape29_out1[3] as i64;
        let constant355_out1 = 2i64;
        let div21_out1 = gather29_out1 / constant355_out1;
        let unsqueeze45_out1 = [div21_out1 as i64];
        let slice31_out1 = squeeze16_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze45_out1[0]]);
        let unsqueeze46_out1 = [div21_out1 as i64];
        let slice32_out1 = squeeze16_out1
            .slice(s![.., .., .., unsqueeze46_out1[0]..9223372036854775807]);
        let neg11_out1 = slice32_out1.neg();
        let concat25_out1 = burn::tensor::Tensor::cat(
            [neg11_out1, slice31_out1].into(),
            3,
        );
        let mul57_out1 = concat25_out1.mul(unsqueeze14_out1.clone());
        let add36_out1 = mul56_out1.add(mul57_out1);
        let mul58_out1 = squeeze17_out1.clone().mul(unsqueeze13_out1);
        let shape30_out1: [i64; 4] = {
            let axes = &squeeze17_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather30_out1 = shape30_out1[3] as i64;
        let constant365_out1 = 2i64;
        let div22_out1 = gather30_out1 / constant365_out1;
        let unsqueeze47_out1 = [div22_out1 as i64];
        let slice33_out1 = squeeze17_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze47_out1[0]]);
        let unsqueeze48_out1 = [div22_out1 as i64];
        let slice34_out1 = squeeze17_out1
            .slice(s![.., .., .., unsqueeze48_out1[0]..9223372036854775807]);
        let neg12_out1 = slice34_out1.neg();
        let concat26_out1 = burn::tensor::Tensor::cat(
            [neg12_out1, slice33_out1].into(),
            3,
        );
        let mul59_out1 = concat26_out1.mul(unsqueeze14_out1);
        let add37_out1 = mul58_out1.add(mul59_out1);
        let (matmul34_out1,) = {
            let q = add36_out1;
            let k = add37_out1;
            let v = squeeze18_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1;
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul34_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul34_out1 = {
                let dims = matmul34_out1.dims();
                matmul34_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul34_out1,)
        };
        let transpose20_out1 = matmul34_out1.permute([0, 2, 1, 3]);
        let unsqueeze49_out1 = [gather28_out1 as i64];
        let constant377_out1: [i64; 1] = [384i64];
        let constant376_out1: [i64; 1] = [-1i64];
        let concat27_out1: [i64; 3usize] = [
            &unsqueeze49_out1[..],
            &constant376_out1[..],
            &constant377_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape14_out1 = transpose20_out1.reshape(concat27_out1);
        let linear22_out1 = self.linear22.forward(reshape14_out1);
        let add39_out1 = add35_out1.add(linear22_out1);
        add39_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule7 {
    layernormalization12: LayerNorm,
    linear23: Linear,
    constant385: burn::module::Param<Tensor<1>>,
    constant386: burn::module::Param<Tensor<1>>,
    constant387: burn::module::Param<Tensor<1>>,
    linear24: Linear,
    layernormalization13: LayerNorm,
    linear25: Linear,
    linear26: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule7 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization12 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear23 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant385: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant386: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant387: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear24 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization13 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear25 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let linear26 = LinearConfig::new(384, 384).with_bias(false).init(device);
        Self {
            layernormalization12,
            linear23,
            constant385,
            constant386,
            constant387,
            linear24,
            layernormalization13,
            linear25,
            linear26,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add39_out1: Tensor<3>,
        unsqueeze13_out1: Tensor<4>,
        unsqueeze14_out1: Tensor<4>,
        where2_out1: Tensor<4>,
    ) -> Tensor<3> {
        let layernormalization12_out1 = {
            let dtype = add39_out1.clone().dtype();
            self.layernormalization12
                .forward(add39_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear23_out1 = self.linear23.forward(layernormalization12_out1);
        let shape31_out1: [i64; 3] = {
            let axes = &linear23_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant379_out1: [i64; 1] = [-1i64];
        let gather31_out1: [i64; 1usize] = constant379_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape31_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape31_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant381_out1: [i64; 1] = [1i64];
        let add40_out1 = {
            let __lhs = gather31_out1;
            let __rhs = constant381_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant382_out1: [i64; 1] = [2i64];
        let div23_out1 = {
            let __lhs = add40_out1;
            let __rhs = constant382_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice35_out1 = linear23_out1.clone().slice(s![.., .., 0..div23_out1[0]]);
        let constant384_out1: [i64; 1] = [2i64];
        let mul62_out1 = {
            let __lhs = div23_out1;
            let __rhs = constant384_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice36_out1 = linear23_out1.slice(s![.., .., div23_out1[0]..mul62_out1[0]]);
        let constant385_out1 = self.constant385.val();
        let div24_out1 = slice35_out1
            .clone()
            .div((constant385_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf6_out1 = div24_out1.erf();
        let constant386_out1 = self.constant386.val();
        let add41_out1 = erf6_out1
            .add((constant386_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul63_out1 = slice35_out1.mul(add41_out1);
        let constant387_out1 = self.constant387.val();
        let mul64_out1 = mul63_out1
            .mul((constant387_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul65_out1 = mul64_out1.mul(slice36_out1);
        let linear24_out1 = self.linear24.forward(mul65_out1);
        let add42_out1 = add39_out1.add(linear24_out1);
        let layernormalization13_out1 = {
            let dtype = add42_out1.clone().dtype();
            self.layernormalization13
                .forward(add42_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear25_out1 = self.linear25.forward(layernormalization13_out1.clone());
        let shape32_out1: [i64; 3] = {
            let axes = &layernormalization13_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather32_out1 = shape32_out1[0] as i64;
        let unsqueeze50_out1 = [gather32_out1 as i64];
        let constant394_out1: [i64; 1] = [64i64];
        let constant391_out1: [i64; 1] = [-1i64];
        let constant392_out1: [i64; 1] = [3i64];
        let constant393_out1: [i64; 1] = [6i64];
        let concat28_out1: [i64; 5usize] = [
            &unsqueeze50_out1[..],
            &constant391_out1[..],
            &constant392_out1[..],
            &constant393_out1[..],
            &constant394_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape15_out1 = linear25_out1.reshape(concat28_out1);
        let transpose21_out1 = reshape15_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose21_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split7_out1, split7_out2, split7_out3] = split_tensors.try_into().unwrap();
        let squeeze19_out1 = split7_out1.squeeze_dims::<4>(&[2]);
        let squeeze20_out1 = split7_out2.squeeze_dims::<4>(&[2]);
        let squeeze21_out1 = split7_out3.squeeze_dims::<4>(&[2]);
        let mul66_out1 = squeeze19_out1.clone().mul(unsqueeze13_out1.clone());
        let shape33_out1: [i64; 4] = {
            let axes = &squeeze19_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather33_out1 = shape33_out1[3] as i64;
        let constant400_out1 = 2i64;
        let div25_out1 = gather33_out1 / constant400_out1;
        let unsqueeze51_out1 = [div25_out1 as i64];
        let slice37_out1 = squeeze19_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze51_out1[0]]);
        let unsqueeze52_out1 = [div25_out1 as i64];
        let slice38_out1 = squeeze19_out1
            .slice(s![.., .., .., unsqueeze52_out1[0]..9223372036854775807]);
        let neg13_out1 = slice38_out1.neg();
        let concat29_out1 = burn::tensor::Tensor::cat(
            [neg13_out1, slice37_out1].into(),
            3,
        );
        let mul67_out1 = concat29_out1.mul(unsqueeze14_out1.clone());
        let add43_out1 = mul66_out1.add(mul67_out1);
        let mul68_out1 = squeeze20_out1.clone().mul(unsqueeze13_out1);
        let shape34_out1: [i64; 4] = {
            let axes = &squeeze20_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather34_out1 = shape34_out1[3] as i64;
        let constant410_out1 = 2i64;
        let div26_out1 = gather34_out1 / constant410_out1;
        let unsqueeze53_out1 = [div26_out1 as i64];
        let slice39_out1 = squeeze20_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze53_out1[0]]);
        let unsqueeze54_out1 = [div26_out1 as i64];
        let slice40_out1 = squeeze20_out1
            .slice(s![.., .., .., unsqueeze54_out1[0]..9223372036854775807]);
        let neg14_out1 = slice40_out1.neg();
        let concat30_out1 = burn::tensor::Tensor::cat(
            [neg14_out1, slice39_out1].into(),
            3,
        );
        let mul69_out1 = concat30_out1.mul(unsqueeze14_out1);
        let add44_out1 = mul68_out1.add(mul69_out1);
        let (matmul40_out1,) = {
            let q = add43_out1;
            let k = add44_out1;
            let v = squeeze21_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where2_out1;
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul40_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul40_out1 = {
                let dims = matmul40_out1.dims();
                matmul40_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul40_out1,)
        };
        let transpose23_out1 = matmul40_out1.permute([0, 2, 1, 3]);
        let unsqueeze55_out1 = [gather32_out1 as i64];
        let constant422_out1: [i64; 1] = [384i64];
        let constant421_out1: [i64; 1] = [-1i64];
        let concat31_out1: [i64; 3usize] = [
            &unsqueeze55_out1[..],
            &constant421_out1[..],
            &constant422_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape16_out1 = transpose23_out1.reshape(concat31_out1);
        let linear26_out1 = self.linear26.forward(reshape16_out1);
        let add46_out1 = add42_out1.add(linear26_out1);
        add46_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule8 {
    layernormalization14: LayerNorm,
    linear27: Linear,
    constant430: burn::module::Param<Tensor<1>>,
    constant431: burn::module::Param<Tensor<1>>,
    constant432: burn::module::Param<Tensor<1>>,
    linear28: Linear,
    layernormalization15: LayerNorm,
    linear29: Linear,
    linear30: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule8 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization14 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear27 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant430: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant431: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant432: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear28 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization15 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear29 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let linear30 = LinearConfig::new(384, 384).with_bias(false).init(device);
        Self {
            layernormalization14,
            linear27,
            constant430,
            constant431,
            constant432,
            linear28,
            layernormalization15,
            linear29,
            linear30,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add46_out1: Tensor<3>,
        unsqueeze13_out1: Tensor<4>,
        unsqueeze14_out1: Tensor<4>,
        where3_out1: Tensor<4>,
    ) -> Tensor<3> {
        let layernormalization14_out1 = {
            let dtype = add46_out1.clone().dtype();
            self.layernormalization14
                .forward(add46_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear27_out1 = self.linear27.forward(layernormalization14_out1);
        let shape35_out1: [i64; 3] = {
            let axes = &linear27_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant424_out1: [i64; 1] = [-1i64];
        let gather35_out1: [i64; 1usize] = constant424_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape35_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape35_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant426_out1: [i64; 1] = [1i64];
        let add47_out1 = {
            let __lhs = gather35_out1;
            let __rhs = constant426_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant427_out1: [i64; 1] = [2i64];
        let div27_out1 = {
            let __lhs = add47_out1;
            let __rhs = constant427_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice41_out1 = linear27_out1.clone().slice(s![.., .., 0..div27_out1[0]]);
        let constant429_out1: [i64; 1] = [2i64];
        let mul72_out1 = {
            let __lhs = div27_out1;
            let __rhs = constant429_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice42_out1 = linear27_out1.slice(s![.., .., div27_out1[0]..mul72_out1[0]]);
        let constant430_out1 = self.constant430.val();
        let div28_out1 = slice41_out1
            .clone()
            .div((constant430_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf7_out1 = div28_out1.erf();
        let constant431_out1 = self.constant431.val();
        let add48_out1 = erf7_out1
            .add((constant431_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul73_out1 = slice41_out1.mul(add48_out1);
        let constant432_out1 = self.constant432.val();
        let mul74_out1 = mul73_out1
            .mul((constant432_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul75_out1 = mul74_out1.mul(slice42_out1);
        let linear28_out1 = self.linear28.forward(mul75_out1);
        let add49_out1 = add46_out1.add(linear28_out1);
        let layernormalization15_out1 = {
            let dtype = add49_out1.clone().dtype();
            self.layernormalization15
                .forward(add49_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear29_out1 = self.linear29.forward(layernormalization15_out1.clone());
        let shape36_out1: [i64; 3] = {
            let axes = &layernormalization15_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather36_out1 = shape36_out1[0] as i64;
        let unsqueeze56_out1 = [gather36_out1 as i64];
        let constant439_out1: [i64; 1] = [64i64];
        let constant436_out1: [i64; 1] = [-1i64];
        let constant437_out1: [i64; 1] = [3i64];
        let constant438_out1: [i64; 1] = [6i64];
        let concat32_out1: [i64; 5usize] = [
            &unsqueeze56_out1[..],
            &constant436_out1[..],
            &constant437_out1[..],
            &constant438_out1[..],
            &constant439_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape17_out1 = linear29_out1.reshape(concat32_out1);
        let transpose24_out1 = reshape17_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose24_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split8_out1, split8_out2, split8_out3] = split_tensors.try_into().unwrap();
        let squeeze22_out1 = split8_out1.squeeze_dims::<4>(&[2]);
        let squeeze23_out1 = split8_out2.squeeze_dims::<4>(&[2]);
        let squeeze24_out1 = split8_out3.squeeze_dims::<4>(&[2]);
        let mul76_out1 = squeeze22_out1.clone().mul(unsqueeze13_out1.clone());
        let shape37_out1: [i64; 4] = {
            let axes = &squeeze22_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather37_out1 = shape37_out1[3] as i64;
        let constant445_out1 = 2i64;
        let div29_out1 = gather37_out1 / constant445_out1;
        let unsqueeze57_out1 = [div29_out1 as i64];
        let slice43_out1 = squeeze22_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze57_out1[0]]);
        let unsqueeze58_out1 = [div29_out1 as i64];
        let slice44_out1 = squeeze22_out1
            .slice(s![.., .., .., unsqueeze58_out1[0]..9223372036854775807]);
        let neg15_out1 = slice44_out1.neg();
        let concat33_out1 = burn::tensor::Tensor::cat(
            [neg15_out1, slice43_out1].into(),
            3,
        );
        let mul77_out1 = concat33_out1.mul(unsqueeze14_out1.clone());
        let add50_out1 = mul76_out1.add(mul77_out1);
        let mul78_out1 = squeeze23_out1.clone().mul(unsqueeze13_out1);
        let shape38_out1: [i64; 4] = {
            let axes = &squeeze23_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather38_out1 = shape38_out1[3] as i64;
        let constant455_out1 = 2i64;
        let div30_out1 = gather38_out1 / constant455_out1;
        let unsqueeze59_out1 = [div30_out1 as i64];
        let slice45_out1 = squeeze23_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze59_out1[0]]);
        let unsqueeze60_out1 = [div30_out1 as i64];
        let slice46_out1 = squeeze23_out1
            .slice(s![.., .., .., unsqueeze60_out1[0]..9223372036854775807]);
        let neg16_out1 = slice46_out1.neg();
        let concat34_out1 = burn::tensor::Tensor::cat(
            [neg16_out1, slice45_out1].into(),
            3,
        );
        let mul79_out1 = concat34_out1.mul(unsqueeze14_out1);
        let add51_out1 = mul78_out1.add(mul79_out1);
        let (matmul46_out1,) = {
            let q = add50_out1;
            let k = add51_out1;
            let v = squeeze24_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1;
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul46_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul46_out1 = {
                let dims = matmul46_out1.dims();
                matmul46_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul46_out1,)
        };
        let transpose26_out1 = matmul46_out1.permute([0, 2, 1, 3]);
        let unsqueeze61_out1 = [gather36_out1 as i64];
        let constant467_out1: [i64; 1] = [384i64];
        let constant466_out1: [i64; 1] = [-1i64];
        let concat35_out1: [i64; 3usize] = [
            &unsqueeze61_out1[..],
            &constant466_out1[..],
            &constant467_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape18_out1 = transpose26_out1.reshape(concat35_out1);
        let linear30_out1 = self.linear30.forward(reshape18_out1);
        let add53_out1 = add49_out1.add(linear30_out1);
        add53_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule9 {
    layernormalization16: LayerNorm,
    linear31: Linear,
    constant475: burn::module::Param<Tensor<1>>,
    constant476: burn::module::Param<Tensor<1>>,
    constant477: burn::module::Param<Tensor<1>>,
    linear32: Linear,
    layernormalization17: LayerNorm,
    linear33: Linear,
    linear34: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule9 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization16 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear31 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant475: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant476: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant477: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear32 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization17 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear33 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let linear34 = LinearConfig::new(384, 384).with_bias(false).init(device);
        Self {
            layernormalization16,
            linear31,
            constant475,
            constant476,
            constant477,
            linear32,
            layernormalization17,
            linear33,
            linear34,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add53_out1: Tensor<3>,
        unsqueeze13_out1: Tensor<4>,
        unsqueeze14_out1: Tensor<4>,
        where3_out1: Tensor<4>,
    ) -> Tensor<3> {
        let layernormalization16_out1 = {
            let dtype = add53_out1.clone().dtype();
            self.layernormalization16
                .forward(add53_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear31_out1 = self.linear31.forward(layernormalization16_out1);
        let shape39_out1: [i64; 3] = {
            let axes = &linear31_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant469_out1: [i64; 1] = [-1i64];
        let gather39_out1: [i64; 1usize] = constant469_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape39_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape39_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant471_out1: [i64; 1] = [1i64];
        let add54_out1 = {
            let __lhs = gather39_out1;
            let __rhs = constant471_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant472_out1: [i64; 1] = [2i64];
        let div31_out1 = {
            let __lhs = add54_out1;
            let __rhs = constant472_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice47_out1 = linear31_out1.clone().slice(s![.., .., 0..div31_out1[0]]);
        let constant474_out1: [i64; 1] = [2i64];
        let mul82_out1 = {
            let __lhs = div31_out1;
            let __rhs = constant474_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice48_out1 = linear31_out1.slice(s![.., .., div31_out1[0]..mul82_out1[0]]);
        let constant475_out1 = self.constant475.val();
        let div32_out1 = slice47_out1
            .clone()
            .div((constant475_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf8_out1 = div32_out1.erf();
        let constant476_out1 = self.constant476.val();
        let add55_out1 = erf8_out1
            .add((constant476_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul83_out1 = slice47_out1.mul(add55_out1);
        let constant477_out1 = self.constant477.val();
        let mul84_out1 = mul83_out1
            .mul((constant477_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul85_out1 = mul84_out1.mul(slice48_out1);
        let linear32_out1 = self.linear32.forward(mul85_out1);
        let add56_out1 = add53_out1.add(linear32_out1);
        let layernormalization17_out1 = {
            let dtype = add56_out1.clone().dtype();
            self.layernormalization17
                .forward(add56_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear33_out1 = self.linear33.forward(layernormalization17_out1.clone());
        let shape40_out1: [i64; 3] = {
            let axes = &layernormalization17_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather40_out1 = shape40_out1[0] as i64;
        let unsqueeze62_out1 = [gather40_out1 as i64];
        let constant484_out1: [i64; 1] = [64i64];
        let constant481_out1: [i64; 1] = [-1i64];
        let constant482_out1: [i64; 1] = [3i64];
        let constant483_out1: [i64; 1] = [6i64];
        let concat36_out1: [i64; 5usize] = [
            &unsqueeze62_out1[..],
            &constant481_out1[..],
            &constant482_out1[..],
            &constant483_out1[..],
            &constant484_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape19_out1 = linear33_out1.reshape(concat36_out1);
        let transpose27_out1 = reshape19_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose27_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split9_out1, split9_out2, split9_out3] = split_tensors.try_into().unwrap();
        let squeeze25_out1 = split9_out1.squeeze_dims::<4>(&[2]);
        let squeeze26_out1 = split9_out2.squeeze_dims::<4>(&[2]);
        let squeeze27_out1 = split9_out3.squeeze_dims::<4>(&[2]);
        let mul86_out1 = squeeze25_out1.clone().mul(unsqueeze13_out1.clone());
        let shape41_out1: [i64; 4] = {
            let axes = &squeeze25_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather41_out1 = shape41_out1[3] as i64;
        let constant490_out1 = 2i64;
        let div33_out1 = gather41_out1 / constant490_out1;
        let unsqueeze63_out1 = [div33_out1 as i64];
        let slice49_out1 = squeeze25_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze63_out1[0]]);
        let unsqueeze64_out1 = [div33_out1 as i64];
        let slice50_out1 = squeeze25_out1
            .slice(s![.., .., .., unsqueeze64_out1[0]..9223372036854775807]);
        let neg17_out1 = slice50_out1.neg();
        let concat37_out1 = burn::tensor::Tensor::cat(
            [neg17_out1, slice49_out1].into(),
            3,
        );
        let mul87_out1 = concat37_out1.mul(unsqueeze14_out1.clone());
        let add57_out1 = mul86_out1.add(mul87_out1);
        let mul88_out1 = squeeze26_out1.clone().mul(unsqueeze13_out1);
        let shape42_out1: [i64; 4] = {
            let axes = &squeeze26_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather42_out1 = shape42_out1[3] as i64;
        let constant500_out1 = 2i64;
        let div34_out1 = gather42_out1 / constant500_out1;
        let unsqueeze65_out1 = [div34_out1 as i64];
        let slice51_out1 = squeeze26_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze65_out1[0]]);
        let unsqueeze66_out1 = [div34_out1 as i64];
        let slice52_out1 = squeeze26_out1
            .slice(s![.., .., .., unsqueeze66_out1[0]..9223372036854775807]);
        let neg18_out1 = slice52_out1.neg();
        let concat38_out1 = burn::tensor::Tensor::cat(
            [neg18_out1, slice51_out1].into(),
            3,
        );
        let mul89_out1 = concat38_out1.mul(unsqueeze14_out1);
        let add58_out1 = mul88_out1.add(mul89_out1);
        let (matmul52_out1,) = {
            let q = add57_out1;
            let k = add58_out1;
            let v = squeeze27_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1;
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul52_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul52_out1 = {
                let dims = matmul52_out1.dims();
                matmul52_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul52_out1,)
        };
        let transpose29_out1 = matmul52_out1.permute([0, 2, 1, 3]);
        let unsqueeze67_out1 = [gather40_out1 as i64];
        let constant512_out1: [i64; 1] = [384i64];
        let constant511_out1: [i64; 1] = [-1i64];
        let concat39_out1: [i64; 3usize] = [
            &unsqueeze67_out1[..],
            &constant511_out1[..],
            &constant512_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape20_out1 = transpose29_out1.reshape(concat39_out1);
        let linear34_out1 = self.linear34.forward(reshape20_out1);
        let add60_out1 = add56_out1.add(linear34_out1);
        add60_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule10 {
    layernormalization18: LayerNorm,
    linear35: Linear,
    constant520: burn::module::Param<Tensor<1>>,
    constant521: burn::module::Param<Tensor<1>>,
    constant522: burn::module::Param<Tensor<1>>,
    linear36: Linear,
    layernormalization19: LayerNorm,
    linear37: Linear,
    linear38: Linear,
    layernormalization20: LayerNorm,
    linear39: Linear,
    constant565: burn::module::Param<Tensor<1>>,
    constant566: burn::module::Param<Tensor<1>>,
    constant567: burn::module::Param<Tensor<1>>,
    linear40: Linear,
    layernormalization21: LayerNorm,
    linear41: Linear,
    linear42: Linear,
    layernormalization22: LayerNorm,
    linear43: Linear,
    constant610: burn::module::Param<Tensor<1>>,
    constant611: burn::module::Param<Tensor<1>>,
    constant612: burn::module::Param<Tensor<1>>,
    linear44: Linear,
    layernormalization23: LayerNorm,
    linear45: Linear,
    linear46: Linear,
    #[module(skip)]
    device: Device,
}
impl Submodule10 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization18 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear35 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant520: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant521: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant522: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear36 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization19 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear37 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let linear38 = LinearConfig::new(384, 384).with_bias(false).init(device);
        let layernormalization20 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear39 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant565: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant566: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant567: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear40 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization21 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear41 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let linear42 = LinearConfig::new(384, 384).with_bias(false).init(device);
        let layernormalization22 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear43 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant610: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant611: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant612: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear44 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization23 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear45 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let linear46 = LinearConfig::new(384, 384).with_bias(false).init(device);
        Self {
            layernormalization18,
            linear35,
            constant520,
            constant521,
            constant522,
            linear36,
            layernormalization19,
            linear37,
            linear38,
            layernormalization20,
            linear39,
            constant565,
            constant566,
            constant567,
            linear40,
            layernormalization21,
            linear41,
            linear42,
            layernormalization22,
            linear43,
            constant610,
            constant611,
            constant612,
            linear44,
            layernormalization23,
            linear45,
            linear46,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add60_out1: Tensor<3>,
        unsqueeze13_out1: Tensor<4>,
        unsqueeze14_out1: Tensor<4>,
        where2_out1: Tensor<4>,
        where3_out1: Tensor<4>,
    ) -> Tensor<3> {
        let layernormalization18_out1 = {
            let dtype = add60_out1.clone().dtype();
            self.layernormalization18
                .forward(add60_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear35_out1 = self.linear35.forward(layernormalization18_out1);
        let shape43_out1: [i64; 3] = {
            let axes = &linear35_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant514_out1: [i64; 1] = [-1i64];
        let gather43_out1: [i64; 1usize] = constant514_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape43_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape43_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant516_out1: [i64; 1] = [1i64];
        let add61_out1 = {
            let __lhs = gather43_out1;
            let __rhs = constant516_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant517_out1: [i64; 1] = [2i64];
        let div35_out1 = {
            let __lhs = add61_out1;
            let __rhs = constant517_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice53_out1 = linear35_out1.clone().slice(s![.., .., 0..div35_out1[0]]);
        let constant519_out1: [i64; 1] = [2i64];
        let mul92_out1 = {
            let __lhs = div35_out1;
            let __rhs = constant519_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice54_out1 = linear35_out1.slice(s![.., .., div35_out1[0]..mul92_out1[0]]);
        let constant520_out1 = self.constant520.val();
        let div36_out1 = slice53_out1
            .clone()
            .div((constant520_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf9_out1 = div36_out1.erf();
        let constant521_out1 = self.constant521.val();
        let add62_out1 = erf9_out1
            .add((constant521_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul93_out1 = slice53_out1.mul(add62_out1);
        let constant522_out1 = self.constant522.val();
        let mul94_out1 = mul93_out1
            .mul((constant522_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul95_out1 = mul94_out1.mul(slice54_out1);
        let linear36_out1 = self.linear36.forward(mul95_out1);
        let add63_out1 = add60_out1.add(linear36_out1);
        let layernormalization19_out1 = {
            let dtype = add63_out1.clone().dtype();
            self.layernormalization19
                .forward(add63_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear37_out1 = self.linear37.forward(layernormalization19_out1.clone());
        let shape44_out1: [i64; 3] = {
            let axes = &layernormalization19_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather44_out1 = shape44_out1[0] as i64;
        let unsqueeze68_out1 = [gather44_out1 as i64];
        let constant529_out1: [i64; 1] = [64i64];
        let constant526_out1: [i64; 1] = [-1i64];
        let constant527_out1: [i64; 1] = [3i64];
        let constant528_out1: [i64; 1] = [6i64];
        let concat40_out1: [i64; 5usize] = [
            &unsqueeze68_out1[..],
            &constant526_out1[..],
            &constant527_out1[..],
            &constant528_out1[..],
            &constant529_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape21_out1 = linear37_out1.reshape(concat40_out1);
        let transpose30_out1 = reshape21_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose30_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split10_out1, split10_out2, split10_out3] = split_tensors
            .try_into()
            .unwrap();
        let squeeze28_out1 = split10_out1.squeeze_dims::<4>(&[2]);
        let squeeze29_out1 = split10_out2.squeeze_dims::<4>(&[2]);
        let squeeze30_out1 = split10_out3.squeeze_dims::<4>(&[2]);
        let mul96_out1 = squeeze28_out1.clone().mul(unsqueeze13_out1.clone());
        let shape45_out1: [i64; 4] = {
            let axes = &squeeze28_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather45_out1 = shape45_out1[3] as i64;
        let constant535_out1 = 2i64;
        let div37_out1 = gather45_out1 / constant535_out1;
        let unsqueeze69_out1 = [div37_out1 as i64];
        let slice55_out1 = squeeze28_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze69_out1[0]]);
        let unsqueeze70_out1 = [div37_out1 as i64];
        let slice56_out1 = squeeze28_out1
            .slice(s![.., .., .., unsqueeze70_out1[0]..9223372036854775807]);
        let neg19_out1 = slice56_out1.neg();
        let concat41_out1 = burn::tensor::Tensor::cat(
            [neg19_out1, slice55_out1].into(),
            3,
        );
        let mul97_out1 = concat41_out1.mul(unsqueeze14_out1.clone());
        let add64_out1 = mul96_out1.add(mul97_out1);
        let mul98_out1 = squeeze29_out1.clone().mul(unsqueeze13_out1.clone());
        let shape46_out1: [i64; 4] = {
            let axes = &squeeze29_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather46_out1 = shape46_out1[3] as i64;
        let constant545_out1 = 2i64;
        let div38_out1 = gather46_out1 / constant545_out1;
        let unsqueeze71_out1 = [div38_out1 as i64];
        let slice57_out1 = squeeze29_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze71_out1[0]]);
        let unsqueeze72_out1 = [div38_out1 as i64];
        let slice58_out1 = squeeze29_out1
            .slice(s![.., .., .., unsqueeze72_out1[0]..9223372036854775807]);
        let neg20_out1 = slice58_out1.neg();
        let concat42_out1 = burn::tensor::Tensor::cat(
            [neg20_out1, slice57_out1].into(),
            3,
        );
        let mul99_out1 = concat42_out1.mul(unsqueeze14_out1.clone());
        let add65_out1 = mul98_out1.add(mul99_out1);
        let (matmul58_out1,) = {
            let q = add64_out1;
            let k = add65_out1;
            let v = squeeze30_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where2_out1;
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul58_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul58_out1 = {
                let dims = matmul58_out1.dims();
                matmul58_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul58_out1,)
        };
        let transpose32_out1 = matmul58_out1.permute([0, 2, 1, 3]);
        let unsqueeze73_out1 = [gather44_out1 as i64];
        let constant557_out1: [i64; 1] = [384i64];
        let constant556_out1: [i64; 1] = [-1i64];
        let concat43_out1: [i64; 3usize] = [
            &unsqueeze73_out1[..],
            &constant556_out1[..],
            &constant557_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape22_out1 = transpose32_out1.reshape(concat43_out1);
        let linear38_out1 = self.linear38.forward(reshape22_out1);
        let add67_out1 = add63_out1.add(linear38_out1);
        let layernormalization20_out1 = {
            let dtype = add67_out1.clone().dtype();
            self.layernormalization20
                .forward(add67_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear39_out1 = self.linear39.forward(layernormalization20_out1);
        let shape47_out1: [i64; 3] = {
            let axes = &linear39_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant559_out1: [i64; 1] = [-1i64];
        let gather47_out1: [i64; 1usize] = constant559_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape47_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape47_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant561_out1: [i64; 1] = [1i64];
        let add68_out1 = {
            let __lhs = gather47_out1;
            let __rhs = constant561_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant562_out1: [i64; 1] = [2i64];
        let div39_out1 = {
            let __lhs = add68_out1;
            let __rhs = constant562_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice59_out1 = linear39_out1.clone().slice(s![.., .., 0..div39_out1[0]]);
        let constant564_out1: [i64; 1] = [2i64];
        let mul102_out1 = {
            let __lhs = div39_out1;
            let __rhs = constant564_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice60_out1 = linear39_out1
            .slice(s![.., .., div39_out1[0]..mul102_out1[0]]);
        let constant565_out1 = self.constant565.val();
        let div40_out1 = slice59_out1
            .clone()
            .div((constant565_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf10_out1 = div40_out1.erf();
        let constant566_out1 = self.constant566.val();
        let add69_out1 = erf10_out1
            .add((constant566_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul103_out1 = slice59_out1.mul(add69_out1);
        let constant567_out1 = self.constant567.val();
        let mul104_out1 = mul103_out1
            .mul((constant567_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul105_out1 = mul104_out1.mul(slice60_out1);
        let linear40_out1 = self.linear40.forward(mul105_out1);
        let add70_out1 = add67_out1.add(linear40_out1);
        let layernormalization21_out1 = {
            let dtype = add70_out1.clone().dtype();
            self.layernormalization21
                .forward(add70_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear41_out1 = self.linear41.forward(layernormalization21_out1.clone());
        let shape48_out1: [i64; 3] = {
            let axes = &layernormalization21_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather48_out1 = shape48_out1[0] as i64;
        let unsqueeze74_out1 = [gather48_out1 as i64];
        let constant574_out1: [i64; 1] = [64i64];
        let constant571_out1: [i64; 1] = [-1i64];
        let constant572_out1: [i64; 1] = [3i64];
        let constant573_out1: [i64; 1] = [6i64];
        let concat44_out1: [i64; 5usize] = [
            &unsqueeze74_out1[..],
            &constant571_out1[..],
            &constant572_out1[..],
            &constant573_out1[..],
            &constant574_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape23_out1 = linear41_out1.reshape(concat44_out1);
        let transpose33_out1 = reshape23_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose33_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split11_out1, split11_out2, split11_out3] = split_tensors
            .try_into()
            .unwrap();
        let squeeze31_out1 = split11_out1.squeeze_dims::<4>(&[2]);
        let squeeze32_out1 = split11_out2.squeeze_dims::<4>(&[2]);
        let squeeze33_out1 = split11_out3.squeeze_dims::<4>(&[2]);
        let mul106_out1 = squeeze31_out1.clone().mul(unsqueeze13_out1.clone());
        let shape49_out1: [i64; 4] = {
            let axes = &squeeze31_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather49_out1 = shape49_out1[3] as i64;
        let constant580_out1 = 2i64;
        let div41_out1 = gather49_out1 / constant580_out1;
        let unsqueeze75_out1 = [div41_out1 as i64];
        let slice61_out1 = squeeze31_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze75_out1[0]]);
        let unsqueeze76_out1 = [div41_out1 as i64];
        let slice62_out1 = squeeze31_out1
            .slice(s![.., .., .., unsqueeze76_out1[0]..9223372036854775807]);
        let neg21_out1 = slice62_out1.neg();
        let concat45_out1 = burn::tensor::Tensor::cat(
            [neg21_out1, slice61_out1].into(),
            3,
        );
        let mul107_out1 = concat45_out1.mul(unsqueeze14_out1.clone());
        let add71_out1 = mul106_out1.add(mul107_out1);
        let mul108_out1 = squeeze32_out1.clone().mul(unsqueeze13_out1.clone());
        let shape50_out1: [i64; 4] = {
            let axes = &squeeze32_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather50_out1 = shape50_out1[3] as i64;
        let constant590_out1 = 2i64;
        let div42_out1 = gather50_out1 / constant590_out1;
        let unsqueeze77_out1 = [div42_out1 as i64];
        let slice63_out1 = squeeze32_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze77_out1[0]]);
        let unsqueeze78_out1 = [div42_out1 as i64];
        let slice64_out1 = squeeze32_out1
            .slice(s![.., .., .., unsqueeze78_out1[0]..9223372036854775807]);
        let neg22_out1 = slice64_out1.neg();
        let concat46_out1 = burn::tensor::Tensor::cat(
            [neg22_out1, slice63_out1].into(),
            3,
        );
        let mul109_out1 = concat46_out1.mul(unsqueeze14_out1.clone());
        let add72_out1 = mul108_out1.add(mul109_out1);
        let (matmul64_out1,) = {
            let q = add71_out1;
            let k = add72_out1;
            let v = squeeze33_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul64_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul64_out1 = {
                let dims = matmul64_out1.dims();
                matmul64_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul64_out1,)
        };
        let transpose35_out1 = matmul64_out1.permute([0, 2, 1, 3]);
        let unsqueeze79_out1 = [gather48_out1 as i64];
        let constant602_out1: [i64; 1] = [384i64];
        let constant601_out1: [i64; 1] = [-1i64];
        let concat47_out1: [i64; 3usize] = [
            &unsqueeze79_out1[..],
            &constant601_out1[..],
            &constant602_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape24_out1 = transpose35_out1.reshape(concat47_out1);
        let linear42_out1 = self.linear42.forward(reshape24_out1);
        let add74_out1 = add70_out1.add(linear42_out1);
        let layernormalization22_out1 = {
            let dtype = add74_out1.clone().dtype();
            self.layernormalization22
                .forward(add74_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear43_out1 = self.linear43.forward(layernormalization22_out1);
        let shape51_out1: [i64; 3] = {
            let axes = &linear43_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant604_out1: [i64; 1] = [-1i64];
        let gather51_out1: [i64; 1usize] = constant604_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape51_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape51_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant606_out1: [i64; 1] = [1i64];
        let add75_out1 = {
            let __lhs = gather51_out1;
            let __rhs = constant606_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant607_out1: [i64; 1] = [2i64];
        let div43_out1 = {
            let __lhs = add75_out1;
            let __rhs = constant607_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice65_out1 = linear43_out1.clone().slice(s![.., .., 0..div43_out1[0]]);
        let constant609_out1: [i64; 1] = [2i64];
        let mul112_out1 = {
            let __lhs = div43_out1;
            let __rhs = constant609_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice66_out1 = linear43_out1
            .slice(s![.., .., div43_out1[0]..mul112_out1[0]]);
        let constant610_out1 = self.constant610.val();
        let div44_out1 = slice65_out1
            .clone()
            .div((constant610_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf11_out1 = div44_out1.erf();
        let constant611_out1 = self.constant611.val();
        let add76_out1 = erf11_out1
            .add((constant611_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul113_out1 = slice65_out1.mul(add76_out1);
        let constant612_out1 = self.constant612.val();
        let mul114_out1 = mul113_out1
            .mul((constant612_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul115_out1 = mul114_out1.mul(slice66_out1);
        let linear44_out1 = self.linear44.forward(mul115_out1);
        let add77_out1 = add74_out1.add(linear44_out1);
        let layernormalization23_out1 = {
            let dtype = add77_out1.clone().dtype();
            self.layernormalization23
                .forward(add77_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear45_out1 = self.linear45.forward(layernormalization23_out1.clone());
        let shape52_out1: [i64; 3] = {
            let axes = &layernormalization23_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather52_out1 = shape52_out1[0] as i64;
        let unsqueeze80_out1 = [gather52_out1 as i64];
        let constant619_out1: [i64; 1] = [64i64];
        let constant616_out1: [i64; 1] = [-1i64];
        let constant617_out1: [i64; 1] = [3i64];
        let constant618_out1: [i64; 1] = [6i64];
        let concat48_out1: [i64; 5usize] = [
            &unsqueeze80_out1[..],
            &constant616_out1[..],
            &constant617_out1[..],
            &constant618_out1[..],
            &constant619_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape25_out1 = linear45_out1.reshape(concat48_out1);
        let transpose36_out1 = reshape25_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose36_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split12_out1, split12_out2, split12_out3] = split_tensors
            .try_into()
            .unwrap();
        let squeeze34_out1 = split12_out1.squeeze_dims::<4>(&[2]);
        let squeeze35_out1 = split12_out2.squeeze_dims::<4>(&[2]);
        let squeeze36_out1 = split12_out3.squeeze_dims::<4>(&[2]);
        let mul116_out1 = squeeze34_out1.clone().mul(unsqueeze13_out1.clone());
        let shape53_out1: [i64; 4] = {
            let axes = &squeeze34_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather53_out1 = shape53_out1[3] as i64;
        let constant625_out1 = 2i64;
        let div45_out1 = gather53_out1 / constant625_out1;
        let unsqueeze81_out1 = [div45_out1 as i64];
        let slice67_out1 = squeeze34_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze81_out1[0]]);
        let unsqueeze82_out1 = [div45_out1 as i64];
        let slice68_out1 = squeeze34_out1
            .slice(s![.., .., .., unsqueeze82_out1[0]..9223372036854775807]);
        let neg23_out1 = slice68_out1.neg();
        let concat49_out1 = burn::tensor::Tensor::cat(
            [neg23_out1, slice67_out1].into(),
            3,
        );
        let mul117_out1 = concat49_out1.mul(unsqueeze14_out1.clone());
        let add78_out1 = mul116_out1.add(mul117_out1);
        let mul118_out1 = squeeze35_out1.clone().mul(unsqueeze13_out1);
        let shape54_out1: [i64; 4] = {
            let axes = &squeeze35_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather54_out1 = shape54_out1[3] as i64;
        let constant635_out1 = 2i64;
        let div46_out1 = gather54_out1 / constant635_out1;
        let unsqueeze83_out1 = [div46_out1 as i64];
        let slice69_out1 = squeeze35_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze83_out1[0]]);
        let unsqueeze84_out1 = [div46_out1 as i64];
        let slice70_out1 = squeeze35_out1
            .slice(s![.., .., .., unsqueeze84_out1[0]..9223372036854775807]);
        let neg24_out1 = slice70_out1.neg();
        let concat50_out1 = burn::tensor::Tensor::cat(
            [neg24_out1, slice69_out1].into(),
            3,
        );
        let mul119_out1 = concat50_out1.mul(unsqueeze14_out1);
        let add79_out1 = mul118_out1.add(mul119_out1);
        let (matmul70_out1,) = {
            let q = add78_out1;
            let k = add79_out1;
            let v = squeeze36_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1;
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul70_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul70_out1 = {
                let dims = matmul70_out1.dims();
                matmul70_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul70_out1,)
        };
        let transpose38_out1 = matmul70_out1.permute([0, 2, 1, 3]);
        let unsqueeze85_out1 = [gather52_out1 as i64];
        let constant647_out1: [i64; 1] = [384i64];
        let constant646_out1: [i64; 1] = [-1i64];
        let concat51_out1: [i64; 3usize] = [
            &unsqueeze85_out1[..],
            &constant646_out1[..],
            &constant647_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape26_out1 = transpose38_out1.reshape(concat51_out1);
        let linear46_out1 = self.linear46.forward(reshape26_out1);
        let add81_out1 = add77_out1.add(linear46_out1);
        add81_out1
    }
}
#[derive(Module, Debug)]
pub struct Submodule11 {
    layernormalization24: LayerNorm,
    linear47: Linear,
    constant655: burn::module::Param<Tensor<1>>,
    constant656: burn::module::Param<Tensor<1>>,
    constant657: burn::module::Param<Tensor<1>>,
    linear48: Linear,
    layernormalization25: LayerNorm,
    linear49: Linear,
    linear50: Linear,
    layernormalization26: LayerNorm,
    linear51: Linear,
    constant700: burn::module::Param<Tensor<1>>,
    constant701: burn::module::Param<Tensor<1>>,
    constant702: burn::module::Param<Tensor<1>>,
    linear52: Linear,
    layernormalization27: LayerNorm,
    #[module(skip)]
    device: Device,
}
impl Submodule11 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let layernormalization24 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear47 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant655: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant656: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant657: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear48 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization25 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear49 = LinearConfig::new(384, 1152).with_bias(false).init(device);
        let linear50 = LinearConfig::new(384, 384).with_bias(false).init(device);
        let layernormalization26 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let linear51 = LinearConfig::new(384, 2304).with_bias(false).init(device);
        let constant700: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant701: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant702: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear52 = LinearConfig::new(1152, 384).with_bias(false).init(device);
        let layernormalization27 = LayerNormConfig::new(384)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        Self {
            layernormalization24,
            linear47,
            constant655,
            constant656,
            constant657,
            linear48,
            layernormalization25,
            linear49,
            linear50,
            layernormalization26,
            linear51,
            constant700,
            constant701,
            constant702,
            linear52,
            layernormalization27,
            device: device.clone(),
        }
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        add81_out1: Tensor<3>,
        unsqueeze13_out1: Tensor<4>,
        unsqueeze14_out1: Tensor<4>,
        where2_out1: Tensor<4>,
    ) -> Tensor<3> {
        let layernormalization24_out1 = {
            let dtype = add81_out1.clone().dtype();
            self.layernormalization24
                .forward(add81_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear47_out1 = self.linear47.forward(layernormalization24_out1);
        let shape55_out1: [i64; 3] = {
            let axes = &linear47_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant649_out1: [i64; 1] = [-1i64];
        let gather55_out1: [i64; 1usize] = constant649_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape55_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape55_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant651_out1: [i64; 1] = [1i64];
        let add82_out1 = {
            let __lhs = gather55_out1;
            let __rhs = constant651_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant652_out1: [i64; 1] = [2i64];
        let div47_out1 = {
            let __lhs = add82_out1;
            let __rhs = constant652_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice71_out1 = linear47_out1.clone().slice(s![.., .., 0..div47_out1[0]]);
        let constant654_out1: [i64; 1] = [2i64];
        let mul122_out1 = {
            let __lhs = div47_out1;
            let __rhs = constant654_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice72_out1 = linear47_out1
            .slice(s![.., .., div47_out1[0]..mul122_out1[0]]);
        let constant655_out1 = self.constant655.val();
        let div48_out1 = slice71_out1
            .clone()
            .div((constant655_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf12_out1 = div48_out1.erf();
        let constant656_out1 = self.constant656.val();
        let add83_out1 = erf12_out1
            .add((constant656_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul123_out1 = slice71_out1.mul(add83_out1);
        let constant657_out1 = self.constant657.val();
        let mul124_out1 = mul123_out1
            .mul((constant657_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul125_out1 = mul124_out1.mul(slice72_out1);
        let linear48_out1 = self.linear48.forward(mul125_out1);
        let add84_out1 = add81_out1.add(linear48_out1);
        let layernormalization25_out1 = {
            let dtype = add84_out1.clone().dtype();
            self.layernormalization25
                .forward(add84_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear49_out1 = self.linear49.forward(layernormalization25_out1.clone());
        let shape56_out1: [i64; 3] = {
            let axes = &layernormalization25_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather56_out1 = shape56_out1[0] as i64;
        let unsqueeze86_out1 = [gather56_out1 as i64];
        let constant664_out1: [i64; 1] = [64i64];
        let constant661_out1: [i64; 1] = [-1i64];
        let constant662_out1: [i64; 1] = [3i64];
        let constant663_out1: [i64; 1] = [6i64];
        let concat52_out1: [i64; 5usize] = [
            &unsqueeze86_out1[..],
            &constant661_out1[..],
            &constant662_out1[..],
            &constant663_out1[..],
            &constant664_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape27_out1 = linear49_out1.reshape(concat52_out1);
        let transpose39_out1 = reshape27_out1.permute([0, 3, 2, 1, 4]);
        let split_tensors = transpose39_out1.split_with_sizes([1, 1, 1].into(), 2);
        let [split13_out1, split13_out2, split13_out3] = split_tensors
            .try_into()
            .unwrap();
        let squeeze37_out1 = split13_out1.squeeze_dims::<4>(&[2]);
        let squeeze38_out1 = split13_out2.squeeze_dims::<4>(&[2]);
        let squeeze39_out1 = split13_out3.squeeze_dims::<4>(&[2]);
        let mul126_out1 = squeeze37_out1.clone().mul(unsqueeze13_out1.clone());
        let shape57_out1: [i64; 4] = {
            let axes = &squeeze37_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather57_out1 = shape57_out1[3] as i64;
        let constant670_out1 = 2i64;
        let div49_out1 = gather57_out1 / constant670_out1;
        let unsqueeze87_out1 = [div49_out1 as i64];
        let slice73_out1 = squeeze37_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze87_out1[0]]);
        let unsqueeze88_out1 = [div49_out1 as i64];
        let slice74_out1 = squeeze37_out1
            .slice(s![.., .., .., unsqueeze88_out1[0]..9223372036854775807]);
        let neg25_out1 = slice74_out1.neg();
        let concat53_out1 = burn::tensor::Tensor::cat(
            [neg25_out1, slice73_out1].into(),
            3,
        );
        let mul127_out1 = concat53_out1.mul(unsqueeze14_out1.clone());
        let add85_out1 = mul126_out1.add(mul127_out1);
        let mul128_out1 = squeeze38_out1.clone().mul(unsqueeze13_out1);
        let shape58_out1: [i64; 4] = {
            let axes = &squeeze38_out1.clone().dims()[0..4];
            let mut output = [0i64; 4];
            for i in 0..4 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather58_out1 = shape58_out1[3] as i64;
        let constant680_out1 = 2i64;
        let div50_out1 = gather58_out1 / constant680_out1;
        let unsqueeze89_out1 = [div50_out1 as i64];
        let slice75_out1 = squeeze38_out1
            .clone()
            .slice(s![.., .., .., 0..unsqueeze89_out1[0]]);
        let unsqueeze90_out1 = [div50_out1 as i64];
        let slice76_out1 = squeeze38_out1
            .slice(s![.., .., .., unsqueeze90_out1[0]..9223372036854775807]);
        let neg26_out1 = slice76_out1.neg();
        let concat54_out1 = burn::tensor::Tensor::cat(
            [neg26_out1, slice75_out1].into(),
            3,
        );
        let mul129_out1 = concat54_out1.mul(unsqueeze14_out1);
        let add86_out1 = mul128_out1.add(mul129_out1);
        let (matmul76_out1,) = {
            let q = add85_out1;
            let k = add86_out1;
            let v = squeeze39_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where2_out1;
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul76_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                burn::tensor::ops::AttentionModuleOptions {
                    scale: Some(0.125f64),
                    softcap: None,
                    is_causal: false,
                },
            );
            let matmul76_out1 = {
                let dims = matmul76_out1.dims();
                matmul76_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul76_out1,)
        };
        let transpose41_out1 = matmul76_out1.permute([0, 2, 1, 3]);
        let unsqueeze91_out1 = [gather56_out1 as i64];
        let constant692_out1: [i64; 1] = [384i64];
        let constant691_out1: [i64; 1] = [-1i64];
        let concat55_out1: [i64; 3usize] = [
            &unsqueeze91_out1[..],
            &constant691_out1[..],
            &constant692_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape28_out1 = transpose41_out1.reshape(concat55_out1);
        let linear50_out1 = self.linear50.forward(reshape28_out1);
        let add88_out1 = add84_out1.add(linear50_out1);
        let layernormalization26_out1 = {
            let dtype = add88_out1.clone().dtype();
            self.layernormalization26
                .forward(add88_out1.clone().cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear51_out1 = self.linear51.forward(layernormalization26_out1);
        let shape59_out1: [i64; 3] = {
            let axes = &linear51_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant694_out1: [i64; 1] = [-1i64];
        let gather59_out1: [i64; 1usize] = constant694_out1
            .iter()
            .map(|&idx| {
                let actual_idx = if idx < 0 {
                    (shape59_out1.len() as i64 + idx) as usize
                } else {
                    idx as usize
                };
                shape59_out1[actual_idx]
            })
            .collect::<alloc::vec::Vec<_>>()
            .try_into()
            .unwrap();
        let constant696_out1: [i64; 1] = [1i64];
        let add89_out1 = {
            let __lhs = gather59_out1;
            let __rhs = constant696_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_add(__rhs[__i]))
        };
        let constant697_out1: [i64; 1] = [2i64];
        let div51_out1 = {
            let __lhs = add89_out1;
            let __rhs = constant697_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| if __rhs[__i] != 0 { __lhs[__i] / __rhs[__i] } else { __lhs[__i] })
        };
        let slice77_out1 = linear51_out1.clone().slice(s![.., .., 0..div51_out1[0]]);
        let constant699_out1: [i64; 1] = [2i64];
        let mul132_out1 = {
            let __lhs = div51_out1;
            let __rhs = constant699_out1;
            core::array::from_fn::<
                i64,
                1usize,
                _,
            >(|__i| (__lhs[__i]).saturating_mul(__rhs[__i]))
        };
        let slice78_out1 = linear51_out1
            .slice(s![.., .., div51_out1[0]..mul132_out1[0]]);
        let constant700_out1 = self.constant700.val();
        let div52_out1 = slice77_out1
            .clone()
            .div((constant700_out1).unsqueeze_dims(&[0isize, 1isize]));
        let erf13_out1 = div52_out1.erf();
        let constant701_out1 = self.constant701.val();
        let add90_out1 = erf13_out1
            .add((constant701_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul133_out1 = slice77_out1.mul(add90_out1);
        let constant702_out1 = self.constant702.val();
        let mul134_out1 = mul133_out1
            .mul((constant702_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul135_out1 = mul134_out1.mul(slice78_out1);
        let linear52_out1 = self.linear52.forward(mul135_out1);
        let add91_out1 = add88_out1.add(linear52_out1);
        let layernormalization27_out1 = {
            let dtype = add91_out1.dtype();
            self.layernormalization27
                .forward(add91_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        layernormalization27_out1
    }
}

#[derive(Module, Debug)]
pub struct Model {
    submodule1: Submodule1,
    submodule2: Submodule2,
    submodule3: Submodule3,
    submodule4: Submodule4,
    submodule5: Submodule5,
    submodule6: Submodule6,
    submodule7: Submodule7,
    submodule8: Submodule8,
    submodule9: Submodule9,
    submodule10: Submodule10,
    submodule11: Submodule11,
    #[module(skip)]
    device: Device,
}


extern crate std;

impl Default for Model {
    fn default() -> Self {
        Self::from_file(
            "/tmp/opencode/burn-bekko/target/release/build/burn-import-204399547f1855e6/out/model/model.bpk",
            &Default::default(),
        )
    }
}

impl Model {
    /// Load model weights from a burnpack file.
    pub fn from_file<P: AsRef<std::path::Path>>(file: P, device: &Device) -> Self {
        let mut model = Self::new(device);
        let mut store = BurnpackStore::from_file(&file);
        model
            .load_from(&mut store)
            .unwrap_or_else(|e| {
                panic!("Failed to load burnpack file {}: {e}", file.as_ref().display())
            });
        model
    }

    /// Load model weights from in-memory bytes.
    ///
    /// The bytes must be the contents of a `.bpk` file.
    pub fn from_bytes(bytes: Bytes, device: &Device) -> Self {
        let mut model = Self::new(device);
        let mut store = BurnpackStore::from_bytes(Some(bytes));
        model
            .load_from(&mut store)
            .unwrap_or_else(|e| panic!("Failed to load burnpack bytes: {e}"));
        model
    }
}

impl Model {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let submodule1 = Submodule1::new(device);
        let submodule2 = Submodule2::new(device);
        let submodule3 = Submodule3::new(device);
        let submodule4 = Submodule4::new(device);
        let submodule5 = Submodule5::new(device);
        let submodule6 = Submodule6::new(device);
        let submodule7 = Submodule7::new(device);
        let submodule8 = Submodule8::new(device);
        let submodule9 = Submodule9::new(device);
        let submodule10 = Submodule10::new(device);
        let submodule11 = Submodule11::new(device);
        Self {
            submodule1,
            submodule2,
            submodule3,
            submodule4,
            submodule5,
            submodule6,
            submodule7,
            submodule8,
            submodule9,
            submodule10,
            submodule11,
            device: device.clone(),
        }
    }

    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        input_ids: Tensor<2, Int>,
        attention_mask: Tensor<2, Int>,
    ) -> Tensor<3> {
        let (add4_out1, unsqueeze13_out1, unsqueeze14_out1, where3_out1, where2_out1) = self
            .submodule1
            .forward(input_ids, attention_mask);
        let add11_out1 = self
            .submodule2
            .forward(
                add4_out1,
                unsqueeze13_out1.clone(),
                unsqueeze14_out1.clone(),
                where3_out1.clone(),
            );
        let add18_out1 = self
            .submodule3
            .forward(
                add11_out1,
                unsqueeze13_out1.clone(),
                unsqueeze14_out1.clone(),
                where3_out1.clone(),
            );
        let add25_out1 = self
            .submodule4
            .forward(
                add18_out1,
                unsqueeze13_out1.clone(),
                unsqueeze14_out1.clone(),
                where2_out1.clone(),
            );
        let add32_out1 = self
            .submodule5
            .forward(
                add25_out1,
                unsqueeze13_out1.clone(),
                unsqueeze14_out1.clone(),
                where3_out1.clone(),
            );
        let add39_out1 = self
            .submodule6
            .forward(
                add32_out1,
                unsqueeze13_out1.clone(),
                unsqueeze14_out1.clone(),
                where3_out1.clone(),
            );
        let add46_out1 = self
            .submodule7
            .forward(
                add39_out1,
                unsqueeze13_out1.clone(),
                unsqueeze14_out1.clone(),
                where2_out1.clone(),
            );
        let add53_out1 = self
            .submodule8
            .forward(
                add46_out1,
                unsqueeze13_out1.clone(),
                unsqueeze14_out1.clone(),
                where3_out1.clone(),
            );
        let add60_out1 = self
            .submodule9
            .forward(
                add53_out1,
                unsqueeze13_out1.clone(),
                unsqueeze14_out1.clone(),
                where3_out1.clone(),
            );
        let add81_out1 = self
            .submodule10
            .forward(
                add60_out1,
                unsqueeze13_out1.clone(),
                unsqueeze14_out1.clone(),
                where2_out1.clone(),
                where3_out1,
            );
        let layernormalization27_out1 = self
            .submodule11
            .forward(add81_out1, unsqueeze13_out1, unsqueeze14_out1, where2_out1);
        layernormalization27_out1
    }
}
