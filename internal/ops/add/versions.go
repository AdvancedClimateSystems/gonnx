package add

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var addVersions = ops.OperatorVersions{
	7:  ops.NewOperatorConstructor(newAdd, 7, addTypeConstraints),
	13: ops.NewOperatorConstructor(newAdd, 13, addTypeConstraints),
	14: ops.NewOperatorConstructor(newAdd, 14, add14TypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return addVersions
}

var add14TypeConstraints = [][]tensor.DataType{
	ops.NumericTypes,
	ops.NumericTypes,
}
