package pow

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
)

var powVersions = ops.OperatorVersions{
	7:  ops.NewOperatorConstructor(newPow, 7, pow7TypeConstraints),
	12: ops.NewOperatorConstructor(newPow, 12, powTypeConstraints),
	13: ops.NewOperatorConstructor(newPow, 13, powTypeConstraints),
	15: ops.NewOperatorConstructor(newPow, 15, powTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return powVersions
}
