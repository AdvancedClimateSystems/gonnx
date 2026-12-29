package lessorequal

import "github.com/advancedclimatesystems/gonnx/v2/internal/ops"

var lessOrEqualVersions = ops.OperatorVersions{
	12: ops.NewOperatorConstructor(newLessOrEqual, 12, lessOrEqualTypeConstraints),
	16: ops.NewOperatorConstructor(newLessOrEqual, 16, lessOrEqualTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return lessOrEqualVersions
}
