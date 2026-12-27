package tanh

import "github.com/advancedclimatesystems/gonnx/v2/internal/ops"

var tanhVersions = ops.OperatorVersions{
	6:  ops.NewOperatorConstructor(newTanh, 6, tanhTypeConstraint),
	13: ops.NewOperatorConstructor(newTanh, 13, tanhTypeConstraint),
}

func GetVersions() ops.OperatorVersions {
	return tanhVersions
}
