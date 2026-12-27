package or

import "github.com/advancedclimatesystems/gonnx/v2/internal/ops"

var orVersions = ops.OperatorVersions{
	7: ops.NewOperatorConstructor(newOr, 7, orTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return orVersions
}
