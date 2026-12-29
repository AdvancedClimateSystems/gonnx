package acosh

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
)

var acoshVersions = ops.OperatorVersions{
	9: newAcosh,
}

func GetVersions() ops.OperatorVersions {
	return acoshVersions
}
