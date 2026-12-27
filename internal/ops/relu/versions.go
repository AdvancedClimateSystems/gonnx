package relu

import "github.com/advancedclimatesystems/gonnx/v2/internal/ops"

var reluVersions = ops.OperatorVersions{
	6:  ops.NewOperatorConstructor(newRelu, 6, reluTypeConstraints),
	13: ops.NewOperatorConstructor(newRelu, 13, reluTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return reluVersions
}
