package cast

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
)

var castVersions = ops.OperatorVersions{
	6:  ops.NewOperatorConstructor(newCast, 6, castTypeConstraints),
	9:  ops.NewOperatorConstructor(newCast, 9, castTypeConstraints),
	13: ops.NewOperatorConstructor(newCast, 13, castTypeConstraints),
	19: ops.NewOperatorConstructor(newCast, 19, castTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return castVersions
}
