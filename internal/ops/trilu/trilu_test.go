package trilu

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

func TestTriluInit(t *testing.T) {
	for value, expected := range map[int64]bool{0: false, 1: true} {
		trilu := &Trilu{}

		assert.NoError(t, trilu.Init(upperNodeProto(value)))
		assert.Equal(t, expected, trilu.upper)
	}
}

func TestTriluInitDefault(t *testing.T) {
	trilu, ok := newTrilu(14, triluTypeConstraints).(*Trilu)

	assert.True(t, ok)
	assert.NoError(t, trilu.Init(ops.EmptyNodeProto()))
	assert.True(t, trilu.upper)
}

func TestTriluInitInvalidAttribute(t *testing.T) {
	trilu := &Trilu{BaseOperator: trilu14BaseOpFixture()}
	err := trilu.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{{Name: "invalid"}}})

	assert.Equal(t, ops.ErrInvalidAttribute("invalid", trilu), err)
}

func TestTrilu(t *testing.T) {
	tests := []struct {
		name     string
		upper    int64
		k        *tensor.Tensor
		data     *tensor.Tensor
		expected any
	}{
		{"upper", 1, nil, tensor.New([]int64{1, 2, 3, 4, 5, 6, 7, 8, 9}, 3, 3), []int64{1, 2, 3, 0, 5, 6, 0, 0, 9}},
		{"lower", 0, nil, tensor.New([]int64{1, 2, 3, 4, 5, 6, 7, 8, 9}, 3, 3), []int64{1, 0, 0, 4, 5, 0, 7, 8, 9}},
		{"wide", 1, nil, tensor.New([]int8{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4), []int8{1, 2, 3, 4, 0, 6, 7, 8}},
		{"tall", 0, nil, tensor.New([]uint8{1, 2, 3, 4, 5, 6}, 3, 2), []uint8{1, 0, 3, 4, 5, 6}},
		{"above the main diagonal", 1, tensor.Scalar(int64(1)), tensor.New([]float32{1, 2, 3, 4}, 2, 2), []float32{0, 2, 0, 0}},
		{"below the main diagonal", 0, tensor.New([]int64{-1}, 1), tensor.New([]float32{1, 2, 3, 4}, 2, 2), []float32{0, 0, 3, 0}},
		{"outside the matrix", 1, tensor.Scalar(int64(9)), tensor.New([]bool{true, true, true, true}, 2, 2), []bool{false, false, false, false}},
		{"batch", 1, nil, tensor.New([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2), []float64{1, 2, 0, 4, 5, 6, 0, 8}},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			trilu := triluVersions[14]()
			assert.NoError(t, trilu.Init(upperNodeProto(test.upper)))

			original := test.data.Clone()

			res, err := trilu.Apply([]*tensor.Tensor{test.data, test.k})
			assert.NoError(t, err)
			assert.Equal(t, test.expected, res[0].Data())
			assert.Equal(t, original, test.data)
		})
	}
}

func TestTriluInvalidInput(t *testing.T) {
	trilu := triluVersions[14]()

	_, err := trilu.Apply([]*tensor.Tensor{tensor.New([]float32{1, 2}, 2), nil})
	assert.Error(t, err)

	_, err = trilu.Apply([]*tensor.Tensor{tensor.New([]float32{1, 2}, 1, 2), tensor.New([]int64{1, 2}, 2)})
	assert.Error(t, err)
}

func TestInputValidationTrilu(t *testing.T) {
	data := tensor.New([]uint32{1, 2}, 1, 2)
	k := tensor.Scalar(int64(0))

	tests := []struct {
		inputs   []*tensor.Tensor
		expected []*tensor.Tensor
		err      error
	}{
		{[]*tensor.Tensor{data, k}, []*tensor.Tensor{data, k}, nil},
		{[]*tensor.Tensor{data}, []*tensor.Tensor{data, nil}, nil},
		{[]*tensor.Tensor{data, k, k}, nil, ops.ErrInvalidOptionalInputCount(3, trilu14BaseOpFixture())},
		{[]*tensor.Tensor{data, data}, nil, ops.ErrInvalidInputType(1, "uint32", trilu14BaseOpFixture())},
	}

	for _, test := range tests {
		validated, err := triluVersions[14]().ValidateInputs(test.inputs)

		assert.Equal(t, test.err, err)

		if test.err == nil {
			assert.Equal(t, test.expected, validated)
		}
	}
}

func trilu14BaseOpFixture() ops.BaseOperator {
	return ops.NewBaseOperator(14, MinTriluInputs, MaxTriluInputs, triluTypeConstraints, "trilu")
}

func upperNodeProto(upper int64) *onnx.NodeProto {
	return &onnx.NodeProto{
		Attribute: []*onnx.AttributeProto{{Name: "upper", I: upper}},
	}
}
