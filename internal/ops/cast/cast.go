package cast

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var castTypeConstraints = [][]tensor.DataType{
	{tensor.Bool, tensor.Int16, tensor.Uint16, tensor.Int32, tensor.Uint32, tensor.Int64, tensor.Uint64, tensor.Float32, tensor.Float64},
}

// minSaturateVersion is the first opset version with the 'saturate' attribute.
const minSaturateVersion = 19

// Cast represents the ONNX cast operator.
type Cast struct {
	ops.BaseOperator

	to int32 // DataType to cast to, as defined by TensorProto
}

// newCast creates a new cast operator.
func newCast(version int, typeConstraints [][]tensor.DataType) ops.Operator {
	return &Cast{
		BaseOperator: ops.NewBaseOperator(
			version,
			1,
			1,
			typeConstraints,
			"cast",
		),
	}
}

// Init initializes the cast operator.
func (c *Cast) Init(n *onnx.NodeProto) error {
	attributes := n.GetAttribute()

	hasTo := false

	for _, attr := range attributes {
		switch {
		case attr.GetName() == "to":
			c.to = int32(attr.GetI())
			hasTo = true
		case attr.GetName() == "saturate" && c.Version() >= minSaturateVersion:
			// 'saturate' only applies to casts to the float8 types, which are not
			// supported, so its value does not change anything.
		default:
			return ops.ErrInvalidAttribute(attr.GetName(), c)
		}
	}

	if !hasTo || (c.Version() < minSaturateVersion && len(attributes) != 1) {
		return ops.ErrInvalidAttributeCount(1, len(attributes), c)
	}

	return nil
}

// Apply applies the cast operator.
func (c *Cast) Apply(inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	out, err := ops.ConvertTensorDtype(inputs[0], c.to)
	if err != nil {
		return nil, err
	}

	return []*tensor.Tensor{out}, nil
}
