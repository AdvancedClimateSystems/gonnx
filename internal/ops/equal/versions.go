package equal

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
)

var equalVersions = ops.OperatorVersions{
	7:  ops.NewOperatorConstructor(newEqual, 7, equal7TypeConstraints),
	11: ops.NewOperatorConstructor(newEqual, 11, equalTypeConstraints),
	13: ops.NewOperatorConstructor(newEqual, 13, equalTypeConstraints),
	19: ops.NewOperatorConstructor(newEqual, 19, equalTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return equalVersions
}
