package abs

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
)

var absVersions = ops.OperatorVersions{
	6:  ops.NewOperatorConstructor(newAbs, 6, absTypeConstraint),
	13: ops.NewOperatorConstructor(newAbs, 13, absTypeConstraint),
}

func GetVersions() ops.OperatorVersions {
	return absVersions
}
