package reducemin

import "github.com/advancedclimatesystems/gonnx/v2/internal/ops"

var reduceMinVersions = ops.OperatorVersions{
	1:  ops.NewOperatorConstructor(newReduceMin, 1, reduceMin11TypeConstraints),
	11: ops.NewOperatorConstructor(newReduceMin, 11, reduceMin11TypeConstraints),
	12: ops.NewOperatorConstructor(newReduceMin, 12, reduceMinTypeConstraints),
	13: ops.NewOperatorConstructor(newReduceMin, 13, reduceMinTypeConstraints),
	18: ops.NewOperatorConstructor(newReduceMin, 18, reduceMin18TypeConstraints),
	20: ops.NewOperatorConstructor(newReduceMin, 20, reduceMin20TypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return reduceMinVersions
}
