package shape

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var shapeTypeConstraints = [][]tensor.DataType{ops.AllTypes}

// Shape represents the ONNX shape operator.
type Shape struct {
	ops.BaseOperator

	// start and end select the axes of which the size is returned, since opset 15. A nil
	// end selects the axes up to and including the last one.
	start int
	end   *int
}

// minSliceVersion is the first opset version with the 'start' and 'end' attributes.
const minSliceVersion = 15

// newShape creates a new shape operator.
func newShape(version int, typeConstraints [][]tensor.DataType) ops.Operator {
	return &Shape{
		BaseOperator: ops.NewBaseOperator(
			version,
			1,
			1,
			typeConstraints,
			"shape",
		),
	}
}

// Init initializes the shape operator.
func (s *Shape) Init(n *onnx.NodeProto) error {
	for _, attr := range n.GetAttribute() {
		if s.Version() < minSliceVersion {
			return ops.ErrInvalidAttribute(attr.GetName(), s)
		}

		switch attr.GetName() {
		case "start":
			s.start = int(attr.GetI())
		case "end":
			end := int(attr.GetI())
			s.end = &end
		default:
			return ops.ErrInvalidAttribute(attr.GetName(), s)
		}
	}

	return nil
}

// Apply applies the shape operator. It returns the shape of the input as a 1D int64
// tensor, or the part of it that the 'start' and 'end' attributes select.
func (s *Shape) Apply(inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	nodeShape := inputs[0].Shape()
	rank := len(nodeShape)

	start := clampAxis(s.start, rank)
	end := rank

	if s.end != nil {
		end = clampAxis(*s.end, rank)
	}

	// A start after the end selects nothing.
	end = max(start, end)

	shape := make([]int64, 0, end-start)

	for _, dimSize := range nodeShape[start:end] {
		shape = append(shape, int64(dimSize))
	}

	out := tensor.New(shape, len(shape))

	return []*tensor.Tensor{out}, nil
}

// clampAxis converts an axis, which counts from the back when negative, to an index in
// the range [0, rank].
func clampAxis(axis, rank int) int {
	if axis < 0 {
		axis += rank
	}

	return min(max(axis, 0), rank)
}
