// RUN: stablehlo-opt --chlo-legalize-to-stablehlo %s | stablehlo-translate --interpret

func.func @main() -> (tensor<2xf16>, tensor<2xbf16>, tensor<2xf32>, tensor<2xf64>) {
  %x16 = stablehlo.constant dense<[0.0, -0.0]> : tensor<2xf16>
  %xb16 = stablehlo.constant dense<[0.0, -0.0]> : tensor<2xbf16>
  %x32 = stablehlo.constant dense<[0.0, -0.0]> : tensor<2xf32>
  %x64 = stablehlo.constant dense<[0.0, -0.0]> : tensor<2xf64>
  %expected16 = stablehlo.constant dense<[0xFC00, 0x7C00]> : tensor<2xf16>
  %expectedb16 = stablehlo.constant dense<[0xFF80, 0x7F80]> : tensor<2xbf16>
  %expected32 = stablehlo.constant dense<[0xFF800000, 0x7F800000]> : tensor<2xf32>
  %expected64 = stablehlo.constant dense<[0xFFF0000000000000, 0x7FF0000000000000]> : tensor<2xf64>
  %0 = chlo.digamma %x16 : tensor<2xf16> -> tensor<2xf16>
  %1 = chlo.digamma %xb16 : tensor<2xbf16> -> tensor<2xbf16>
  %2 = chlo.digamma %x32 : tensor<2xf32> -> tensor<2xf32>
  %3 = chlo.digamma %x64 : tensor<2xf64> -> tensor<2xf64>
  check.expect_eq %0, %expected16 : tensor<2xf16>
  check.expect_eq %1, %expectedb16 : tensor<2xbf16>
  check.expect_eq %2, %expected32 : tensor<2xf32>
  check.expect_eq %3, %expected64 : tensor<2xf64>
  return %0, %1, %2, %3 : tensor<2xf16>, tensor<2xbf16>, tensor<2xf32>, tensor<2xf64>
}
