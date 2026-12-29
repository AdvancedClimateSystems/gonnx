package prelu

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var preluVersions = ops.OperatorVersions{
	7:  ops.NewOperatorConstructor(newPRelu, 7, [][]tensor.DataType{{tensor.Float32, tensor.Float64}, {tensor.Float32, tensor.Float64}}),
	9:  ops.NewOperatorConstructor(newPRelu, 9, preluTypeConstraints),
	16: ops.NewOperatorConstructor(newPRelu, 16, preluTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return preluVersions
}
