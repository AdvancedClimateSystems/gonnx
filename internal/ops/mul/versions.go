package mul

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var mulVersions = ops.OperatorVersions{
	7:  ops.NewOperatorConstructor(newMul, 7, mulTypeConstraints),
	13: ops.NewOperatorConstructor(newMul, 13, mulTypeConstraints),
	14: ops.NewOperatorConstructor(newMul, 14, mul14TypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return mulVersions
}

var mul14TypeConstraints = [][]tensor.DataType{
	ops.NumericTypes,
	ops.NumericTypes,
}
