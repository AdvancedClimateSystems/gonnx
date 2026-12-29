package greaterorequal

import "github.com/advancedclimatesystems/gonnx/v2/internal/ops"

var greaterOrEqualVersions = ops.OperatorVersions{
	12: ops.NewOperatorConstructor(newGreaterOrEqual, 12, greaterOrEqualTypeConstraints),
	16: ops.NewOperatorConstructor(newGreaterOrEqual, 16, greaterOrEqualTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return greaterOrEqualVersions
}
