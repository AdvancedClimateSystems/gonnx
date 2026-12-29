package sub

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var subVersions = ops.OperatorVersions{
	7:  ops.NewOperatorConstructor(newSub, 7, subTypeConstraints),
	13: ops.NewOperatorConstructor(newSub, 13, subTypeConstraints),
	14: ops.NewOperatorConstructor(newSub, 14, sub14TypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return subVersions
}

var sub14TypeConstraints = [][]tensor.DataType{
	ops.NumericTypes,
	ops.NumericTypes,
}
