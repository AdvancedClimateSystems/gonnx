package sinh

import "github.com/advancedclimatesystems/gonnx/v2/internal/ops"

var sinhVersions = ops.OperatorVersions{
	9: ops.NewOperatorConstructor(newSinh, 9, sinhTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return sinhVersions
}
