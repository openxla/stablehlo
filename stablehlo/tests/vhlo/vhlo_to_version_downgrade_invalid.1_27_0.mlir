// RUN: stablehlo-opt --stablehlo-legalize-to-vhlo --vhlo-to-version='target=1.27.0' --verify-diagnostics --split-input-file %s

// expected-error @+1 {{failed to convert VHLO to v1.27.0}}
module {
  func.func @while_with_future_type(%arg0: tensor<i1>, %arg1: !stablehlo.future<tensor<2xf32>>) -> !stablehlo.future<tensor<2xf32>> {
    // expected-error @+1 {{failed to legalize operation 'vhlo.while_v1' that was explicitly marked illegal}}
    %0:2 = "stablehlo.while"(%arg0, %arg1) ({
      ^bb0(%arg2: tensor<i1>, %arg3: !stablehlo.future<tensor<2xf32>>):
        "stablehlo.return"(%arg2) : (tensor<i1>) -> ()
    }, {
      ^bb0(%arg2: tensor<i1>, %arg3: !stablehlo.future<tensor<2xf32>>):
        "stablehlo.return"(%arg2, %arg3) : (tensor<i1>, !stablehlo.future<tensor<2xf32>>) -> ()
    }) : (tensor<i1>, !stablehlo.future<tensor<2xf32>>) -> (tensor<i1>, !stablehlo.future<tensor<2xf32>>)
    func.return %0#1 : !stablehlo.future<tensor<2xf32>>
  }
}

// -----

// expected-error @+1 {{failed to convert VHLO to v1.27.0}}
module {
  "vhlo.func_v1"() <{
    arg_attrs = #vhlo.array_v1<[]>,
    function_type = #vhlo.type_v1<!vhlo.func_v1<(!vhlo.tensor_v1<!vhlo.bool_v1>, !vhlo.future_v1<!vhlo.tensor_v1<2x!vhlo.f32_v1>>) -> ()>>,
    res_attrs = #vhlo.array_v1<[]>,
    sym_name = #vhlo.string_v1<"return_with_future_type">,
    sym_visibility = #vhlo.string_v1<"private">
  }> ({
    ^bb0(%arg0: !vhlo.tensor_v1<!vhlo.bool_v1>, %arg1: !vhlo.future_v1<!vhlo.tensor_v1<2x!vhlo.f32_v1>>):
      "vhlo.if_v1"(%arg0) ({
        // expected-error @+1 {{failed to legalize operation 'vhlo.return_v1' that was explicitly marked illegal}}
        "vhlo.return_v1"(%arg1) : (!vhlo.future_v1<!vhlo.tensor_v1<2x!vhlo.f32_v1>>) -> ()
      }, {
        "vhlo.return_v1"(%arg1) : (!vhlo.future_v1<!vhlo.tensor_v1<2x!vhlo.f32_v1>>) -> ()
      }) : (!vhlo.tensor_v1<!vhlo.bool_v1>) -> ()
      "vhlo.return_v1"() : () -> ()
  }) : () -> ()
}
