package identity

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
)

var identityVersions = ops.OperatorVersions{
	13: ops.NewOperatorConstructor(newIdentity, 13, identityTypeConstraints),
	14: ops.NewOperatorConstructor(newIdentity, 14, identityTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return identityVersions
}
