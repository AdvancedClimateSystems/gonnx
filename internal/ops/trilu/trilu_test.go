package trilu

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

func TestTriluInit(t *testing.T) {
	// Test with upper = 1 (default, upper triangular)
	attrs := makeUpperAttrProto(1)
	op := Trilu{}
	err := op.Init(attrs)
	assert.NoError(t, err)
	assert.Equal(t, true, op.upper)

	// Test with upper = 0 (lower triangular)
	attrs = makeUpperAttrProto(0)
	op = Trilu{}
	err = op.Init(attrs)
	assert.NoError(t, err)
	assert.Equal(t, false, op.upper)
}

func TestTriluInitDefault(t *testing.T) {
	op, ok := newTrilu(14, triluTypeConstraints).(*Trilu)
	assert.True(t, ok)

	err := op.Init(ops.EmptyNodeProto())
	assert.Nil(t, err)
	assert.Equal(t, true, op.upper) // Default is true
}

func TestTriluInitInvalidAttrName(t *testing.T) {
	op := Trilu{BaseOperator: ops.NewBaseOperator(14, 1, 2, triluTypeConstraints, "trilu")}
	err := op.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{{Name: "invalid"}}})
	assert.EqualError(t, err, "trilu v14 attribute error: invalid attribute invalid")
}

func TestTrilu(t *testing.T) {
	square := []int64{1, 2, 3, 4, 5, 6, 7, 8, 9}
	wide := []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}

	tests := []struct {
		upper     int64
		data      any
		dataShape []int
		k         *tensor.Tensor
		expected  any
	}{
		{1, square, []int{3, 3}, tensor.Scalar(int64(0)), []int64{1, 2, 3, 0, 5, 6, 0, 0, 9}},
		{0, square, []int{3, 3}, tensor.Scalar(int64(0)), []int64{1, 0, 0, 4, 5, 0, 7, 8, 9}},
		// Without k the main diagonal is used.
		{1, square, []int{3, 3}, nil, []int64{1, 2, 3, 0, 5, 6, 0, 0, 9}},
		{0, square, []int{3, 3}, nil, []int64{1, 0, 0, 4, 5, 0, 7, 8, 9}},
		// A positive k moves the diagonal up, a negative k moves it down.
		{1, square, []int{3, 3}, tensor.Scalar(int64(1)), []int64{0, 2, 3, 0, 0, 6, 0, 0, 0}},
		{1, square, []int{3, 3}, tensor.Scalar(int64(-1)), []int64{1, 2, 3, 4, 5, 6, 0, 8, 9}},
		{0, square, []int{3, 3}, tensor.Scalar(int64(1)), []int64{1, 2, 0, 4, 5, 6, 7, 8, 9}},
		{0, square, []int{3, 3}, tensor.Scalar(int64(-1)), []int64{0, 0, 0, 4, 0, 0, 7, 8, 0}},
		// A diagonal outside of the matrix keeps everything or nothing.
		{1, square, []int{3, 3}, tensor.Scalar(int64(7)), []int64{0, 0, 0, 0, 0, 0, 0, 0, 0}},
		{1, square, []int{3, 3}, tensor.Scalar(int64(-7)), square},
		{0, square, []int{3, 3}, tensor.Scalar(int64(7)), square},
		{0, square, []int{3, 3}, tensor.Scalar(int64(-7)), []int64{0, 0, 0, 0, 0, 0, 0, 0, 0}},
		// k may also be given as a tensor with one element.
		{1, square, []int{3, 3}, tensor.New([]int64{1}, 1), []int64{0, 2, 3, 0, 0, 6, 0, 0, 0}},
		// Matrices that are not square.
		{1, wide, []int{3, 4}, tensor.Scalar(int64(0)), []int64{1, 2, 3, 4, 0, 6, 7, 8, 0, 0, 11, 12}},
		{0, wide, []int{3, 4}, tensor.Scalar(int64(0)), []int64{1, 0, 0, 0, 5, 6, 0, 0, 9, 10, 11, 0}},
		{1, wide, []int{4, 3}, tensor.Scalar(int64(0)), []int64{1, 2, 3, 0, 5, 6, 0, 0, 9, 0, 0, 0}},
		{0, wide, []int{4, 3}, tensor.Scalar(int64(0)), []int64{1, 0, 0, 4, 5, 0, 7, 8, 9, 10, 11, 12}},
		// Every matrix of a batch is handled separately.
		{1, wide, []int{3, 2, 2}, tensor.Scalar(int64(0)), []int64{1, 2, 0, 4, 5, 6, 0, 8, 9, 10, 0, 12}},
		{0, wide, []int{1, 3, 2, 2}, tensor.Scalar(int64(-1)), []int64{0, 0, 3, 0, 0, 0, 7, 0, 0, 0, 11, 0}},
		// Other data types.
		{1, []float32{1, 2, 3, 4}, []int{2, 2}, nil, []float32{1, 2, 0, 4}},
		{0, []uint8{1, 2, 3, 4}, []int{2, 2}, nil, []uint8{1, 0, 3, 4}},
		{0, []bool{true, true, true, true}, []int{2, 2}, nil, []bool{true, false, true, true}},
		// Empty matrices.
		{1, []float32{}, []int{2, 0, 3}, nil, []float32(nil)},
	}

	for _, test := range tests {
		op := triluVersions[14]()
		err := op.Init(makeUpperAttrProto(test.upper))
		assert.Nil(t, err)

		in := ops.TensorWithBackingFixture(test.data, test.dataShape...)

		res, err := op.Apply([]*tensor.Tensor{in, test.k})
		assert.Nil(t, err)

		if err == nil {
			assert.Equal(t, test.expected, res[0].Data())
			assert.Equal(t, tensor.Shape(test.dataShape), res[0].Shape())
			// The input must not be modified.
			assert.Equal(t, test.data, in.Data())
		}
	}
}

func TestTriluInvalidInputs(t *testing.T) {
	op := triluVersions[14]()
	assert.Nil(t, op.Init(ops.EmptyNodeProto()))

	_, err := op.Apply([]*tensor.Tensor{ops.TensorWithBackingFixture([]int64{1, 2}, 2), nil})
	assert.Equal(t, ops.ErrInvalidInput("input tensor must be at least rank 2", trilu14BaseOpFixture()), err)

	_, err = op.Apply([]*tensor.Tensor{
		ops.TensorWithBackingFixture([]int64{1, 2, 3, 4}, 2, 2),
		ops.TensorWithBackingFixture([]int64{1, 2}, 2),
	})
	assert.Equal(t, ops.ErrInvalidInput("k must be a scalar", trilu14BaseOpFixture()), err)
}

func TestInputValidationTrilu(t *testing.T) {
	tests := []struct {
		inputs []*tensor.Tensor
		err    error
	}{
		{
			[]*tensor.Tensor{
				ops.TensorWithBackingFixture([]uint32{1, 2}, 2),
				tensor.Scalar(int64(0)),
			},
			nil,
		},
		{
			[]*tensor.Tensor{ops.TensorWithBackingFixture([]uint32{1, 2}, 2)},
			nil,
		},
		{
			[]*tensor.Tensor{
				ops.TensorWithBackingFixture([]int64{1, 2}, 2),
				ops.TensorWithBackingFixture([]int64{1, 2}, 2),
				ops.TensorWithBackingFixture([]int64{1, 2}, 2),
			},
			ops.ErrInvalidOptionalInputCount(3, trilu14BaseOpFixture()),
		},
		{
			[]*tensor.Tensor{
				ops.TensorWithBackingFixture([]int64{1, 2}, 2),
				tensor.Scalar(int32(0)),
			},
			ops.ErrInvalidInputType(1, "int32", trilu14BaseOpFixture()),
		},
	}

	for _, test := range tests {
		trilu := triluVersions[14]()
		validated, err := trilu.ValidateInputs(test.inputs)

		assert.Equal(t, test.err, err)

		if test.err == nil {
			assert.Len(t, validated, 2)
			assert.Equal(t, test.inputs[0], validated[0])
		}
	}
}

func trilu14BaseOpFixture() ops.BaseOperator {
	return ops.NewBaseOperator(14, 1, 2, triluTypeConstraints, "trilu")
}

func makeUpperAttrProto(upper int64) *onnx.NodeProto {
	return &onnx.NodeProto{
		Attribute: []*onnx.AttributeProto{{Name: "upper", I: upper}},
	}
}
