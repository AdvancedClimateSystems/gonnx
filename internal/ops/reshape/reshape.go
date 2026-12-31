package reshape

import (
	"slices"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var reshapeTypeConstraints = [][]tensor.DataType{ops.AllTypes, {tensor.Int64}}

const (
	ReshapeMinInputs = 2
	ReshapeMaxInputs = 2
)

// Reshape represents the ONNX reshape operator.
type Reshape struct {
	ops.BaseOperator

	// allowZero makes a 0 in the new shape an empty dimension instead of a copy of the
	// size of that dimension of the input. It exists since opset 14.
	allowZero bool
}

// minAllowZeroVersion is the first opset version with the 'allowzero' attribute.
const minAllowZeroVersion = 14

// newReshape creates a new reshape operator.
func newReshape(version int, typeConstraints [][]tensor.DataType) ops.Operator {
	return &Reshape{
		BaseOperator: ops.NewBaseOperator(
			version,
			ReshapeMinInputs,
			ReshapeMaxInputs,
			typeConstraints,
			"reshape",
		),
	}
}

// Init initializes the reshape operator.
func (r *Reshape) Init(n *onnx.NodeProto) error {
	for _, attr := range n.GetAttribute() {
		if attr.GetName() != "allowzero" || r.Version() < minAllowZeroVersion {
			return ops.ErrInvalidAttribute(attr.GetName(), r)
		}

		r.allowZero = attr.GetI() == 1
	}

	return nil
}

// Apply applies the reshape operator.
func (r *Reshape) Apply(inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	t := inputs[0]

	newShape, err := ops.AnyToIntSlice(inputs[1].Data())
	if err != nil {
		return nil, err
	}

	err = processShape(newShape, t.Shape(), r.allowZero)
	if err != nil {
		return nil, err
	}

	out, err := t.Reshape(newShape...)
	if err != nil {
		return nil, err
	}

	return []*tensor.Tensor{out}, nil
}

func processShape(newShape, currentShape []int, allowZero bool) error {
	if allowZero && slices.Contains(newShape, 0) && slices.Contains(newShape, -1) {
		return ops.ErrDimension("a shape with a 0 dim size cannot have a -1 dim size when allowzero is set")
	}

	for i := 0; i < len(newShape); i++ {
		if newShape[i] == 0 && !allowZero {
			if i >= len(currentShape) {
				return ops.ErrDimension("could not infer dim size")
			}

			newShape[i] = currentShape[i]
		}
	}

	// Calculate the total number of elements in the original tensor.
	totalSize := ops.NElements(currentShape...)

	for i := 0; i < len(newShape); i++ {
		// When encountering a -1 dim size, calculate which size this should be.
		if newShape[i] == -1 {
			remainingSize := totalSize

			for j := 0; j < len(newShape); j++ {
				if j == i {
					continue
				}

				if newShape[j] == -1 {
					return ops.ErrDimension("at most one -1 dim size is allowed")
				}

				remainingSize /= newShape[j]
			}

			newShape[i] = remainingSize

			break
		}
	}

	return nil
}
