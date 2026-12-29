package trilu

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var triluTypeConstraints = [][]tensor.DataType{ops.AllTypes, {tensor.Int64}}

// minTriluRank is the minimum rank of the input of trilu: the last two dimensions form
// the matrices of which the triangular part is taken.
const minTriluRank = 2

// Trilu represents the ONNX trilu operator.
type Trilu struct {
	ops.BaseOperator

	upper bool
}

// newTrilu creates a new trilu operator.
func newTrilu(version int, typeConstraint [][]tensor.DataType) ops.Operator {
	return &Trilu{
		BaseOperator: ops.NewBaseOperator(
			version,
			1,
			2,
			typeConstraint,
			"trilu",
		),
		upper: true, // Default is true as per ONNX spec
	}
}

// Init initializes the trilu operator.
func (t *Trilu) Init(n *onnx.NodeProto) error {
	for _, attr := range n.GetAttribute() {
		switch attr.GetName() {
		case "upper":
			t.upper = attr.GetI() == 1
		default:
			return ops.ErrInvalidAttribute(attr.GetName(), t)
		}
	}

	return nil
}

// Apply applies the trilu operator.
func (t *Trilu) Apply(inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	data := inputs[0]

	var k int

	if inputs[1] != nil {
		if inputs[1].Size() != 1 {
			return nil, ops.ErrInvalidInput("k must be a scalar", t.BaseOperator)
		}

		k = int(tensor.Data[int64](inputs[1])[0])
	}

	if data.Rank() < minTriluRank {
		return nil, ops.ErrInvalidInput("input tensor must be at least rank 2", t.BaseOperator)
	}

	out := data.Clone()

	switch backing := out.Data().(type) {
	case []float32:
		zeroTriangle(backing, out.Shape(), k, t.upper)
	case []float64:
		zeroTriangle(backing, out.Shape(), k, t.upper)
	case []int8:
		zeroTriangle(backing, out.Shape(), k, t.upper)
	case []int16:
		zeroTriangle(backing, out.Shape(), k, t.upper)
	case []int32:
		zeroTriangle(backing, out.Shape(), k, t.upper)
	case []int64:
		zeroTriangle(backing, out.Shape(), k, t.upper)
	case []uint8:
		zeroTriangle(backing, out.Shape(), k, t.upper)
	case []uint16:
		zeroTriangle(backing, out.Shape(), k, t.upper)
	case []uint32:
		zeroTriangle(backing, out.Shape(), k, t.upper)
	case []uint64:
		zeroTriangle(backing, out.Shape(), k, t.upper)
	case []bool:
		zeroTriangle(backing, out.Shape(), k, t.upper)
	default:
		return nil, ops.ErrInvalidType(out.DataType())
	}

	return []*tensor.Tensor{out}, nil
}

// zeroTriangle zeroes, in every matrix formed by the last two dimensions of shape, the
// elements that are not part of the requested triangle. The upper triangle keeps the
// elements on and above the k-th diagonal, the lower triangle those on and below it.
func zeroTriangle[T tensor.Element](data []T, shape tensor.Shape, k int, upper bool) {
	rows := shape[len(shape)-2]
	cols := shape[len(shape)-1]

	if rows == 0 || cols == 0 {
		return
	}

	var zero T

	for matrix := 0; matrix < len(data); matrix += rows * cols {
		for row := range rows {
			line := data[matrix+row*cols:][:cols]

			// The elements in columns [from, to) are zeroed.
			from, to := row+k+1, cols
			if upper {
				from, to = 0, row+k
			}

			from = min(max(from, 0), cols)
			to = min(max(to, 0), cols)

			for col := from; col < to; col++ {
				line[col] = zero
			}
		}
	}
}
