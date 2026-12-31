package reducemean

import "github.com/advancedclimatesystems/gonnx/v2/internal/ops"

var reduceMeanVersions = ops.OperatorVersions{
	1:  ops.NewOperatorConstructor(newReduceMean, 1, reduceMeanTypeConstraints),
	11: ops.NewOperatorConstructor(newReduceMean, 11, reduceMeanTypeConstraints),
	13: ops.NewOperatorConstructor(newReduceMean, 13, reduceMeanTypeConstraints),
	18: ops.NewOperatorConstructor(newReduceMean, 18, reduceMean18TypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return reduceMeanVersions
}
