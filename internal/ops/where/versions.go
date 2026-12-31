package where

import "github.com/advancedclimatesystems/gonnx/v2/internal/ops"

var whereVersions = ops.OperatorVersions{
	9:  ops.NewOperatorConstructor(newWhere, 9, whereTypeConstraints),
	16: ops.NewOperatorConstructor(newWhere, 16, whereTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return whereVersions
}
