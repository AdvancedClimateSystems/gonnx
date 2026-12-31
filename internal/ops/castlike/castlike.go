package castlike

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

// castLikeTypeConstraints holds, for both the input and the target type, the data types
// the Cast operator supports.
var castLikeTypeConstraints = [][]tensor.DataType{
	{tensor.Bool, tensor.Int16, tensor.Uint16, tensor.Int32, tensor.Uint32, tensor.Int64, tensor.Uint64, tensor.Float32, tensor.Float64},
	{tensor.Bool, tensor.Int16, tensor.Uint16, tensor.Int32, tensor.Uint32, tensor.Int64, tensor.Uint64, tensor.Float32, tensor.Float64},
}

// minSaturateVersion is the first opset version with the 'saturate' attribute.
const minSaturateVersion = 19

// CastLike represents the ONNX castlike operator.
type CastLike struct {
	ops.BaseOperator
}

// newCastLike creates a new castlike operator.
func newCastLike(version int, typeConstraints [][]tensor.DataType) ops.Operator {
	return &CastLike{
		BaseOperator: ops.NewBaseOperator(
			version,
			2,
			2,
			typeConstraints,
			"castlike",
		),
	}
}

// Init initializes the castlike operator.
func (c *CastLike) Init(n *onnx.NodeProto) error {
	for _, attr := range n.GetAttribute() {
		// 'saturate' only applies to casts to the float8 types, which are not supported,
		// so its value does not change anything.
		if attr.GetName() != "saturate" || c.Version() < minSaturateVersion {
			return ops.ErrInvalidAttribute(attr.GetName(), c)
		}
	}

	return nil
}

// Apply applies the castlike operator: it casts the first input to the data type of the
// second input. The values of the second input are not used.
func (c *CastLike) Apply(inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	to, err := ops.DTypeToONNXType(inputs[1].DataType())
	if err != nil {
		return nil, err
	}

	out, err := ops.ConvertTensorDtype(inputs[0], to)
	if err != nil {
		return nil, err
	}

	return []*tensor.Tensor{out}, nil
}
