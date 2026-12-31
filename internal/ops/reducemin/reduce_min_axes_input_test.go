package reducemin

import (
	"math"
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

func attrsFixture(attrs ...*onnx.AttributeProto) *onnx.NodeProto {
	return &onnx.NodeProto{Attribute: attrs}
}

func TestReduceMinAxesInputInit(t *testing.T) {
	// Since opset 18 a node without attributes is valid, and 'axes' is an input.
	op := reduceMinVersions[18]()
	assert.Nil(t, op.Init(ops.EmptyNodeProto()))
	assert.Nil(t, op.Init(attrsFixture(
		&onnx.AttributeProto{Name: "keepdims", I: 0},
		&onnx.AttributeProto{Name: "noop_with_empty_axes", I: 1},
	)))

	err := op.Init(attrsFixture(&onnx.AttributeProto{Name: "axes", Ints: []int64{0}}))
	assert.Equal(t, ops.ErrInvalidAttribute("axes", op), err)

	// Before opset 18 'noop_with_empty_axes' does not exist.
	old := reduceMinVersions[13]()
	err = old.Init(attrsFixture(&onnx.AttributeProto{Name: "noop_with_empty_axes", I: 1}))
	assert.Equal(t, ops.ErrInvalidAttribute("noop_with_empty_axes", old), err)
}

func TestReduceMinAxesInput(t *testing.T) {
	data := []float32{1, 5, 3, 4, 2, 6}

	tests := []struct {
		version       int64
		attrs         *onnx.NodeProto
		axes          *tensor.Tensor
		expected      []float32
		expectedShape tensor.Shape
	}{
		{18, ops.EmptyNodeProto(), tensor.New([]int64{1}, 1), []float32{1, 2}, tensor.Shape{2, 1}},
		{18, ops.EmptyNodeProto(), tensor.New([]int64{-2}, 1), []float32{1, 2, 3}, tensor.Shape{1, 3}},
		{
			18,
			attrsFixture(&onnx.AttributeProto{Name: "keepdims", I: 0}),
			tensor.New([]int64{1}, 1),
			[]float32{1, 2},
			tensor.Shape{2},
		},
		{18, ops.EmptyNodeProto(), tensor.New([]int64{0, 1}, 2), []float32{1}, tensor.Shape{1, 1}},
		// Without axes, or with empty axes, all axes are reduced.
		{18, ops.EmptyNodeProto(), nil, []float32{1}, tensor.Shape{1, 1}},
		{18, ops.EmptyNodeProto(), tensor.New([]int64{}, 0), []float32{1}, tensor.Shape{1, 1}},
		// Unless 'noop_with_empty_axes' is set: then the input is returned.
		{
			18,
			attrsFixture(&onnx.AttributeProto{Name: "noop_with_empty_axes", I: 1}),
			nil,
			data,
			tensor.Shape{2, 3},
		},
		{
			18,
			attrsFixture(&onnx.AttributeProto{Name: "noop_with_empty_axes", I: 1}),
			tensor.New([]int64{}, 0),
			data,
			tensor.Shape{2, 3},
		},
		// 'noop_with_empty_axes' does nothing when there are axes.
		{
			18,
			attrsFixture(&onnx.AttributeProto{Name: "noop_with_empty_axes", I: 1}),
			tensor.New([]int64{1}, 1),
			[]float32{1, 2},
			tensor.Shape{2, 1},
		},
		{20, ops.EmptyNodeProto(), tensor.New([]int64{1}, 1), []float32{1, 2}, tensor.Shape{2, 1}},
	}

	for _, test := range tests {
		op := reduceMinVersions[test.version]()
		assert.Nil(t, op.Init(test.attrs))

		inputs := []*tensor.Tensor{ops.TensorWithBackingFixture(data, 2, 3)}
		if test.axes != nil {
			inputs = append(inputs, test.axes)
		}

		inputs, err := op.ValidateInputs(inputs)
		assert.Nil(t, err)

		res, err := op.Apply(inputs)
		assert.Nil(t, err)

		if err == nil {
			assert.Equal(t, test.expectedShape, res[0].Shape())
			assert.Equal(t, test.expected, res[0].Data())
		}
	}
}

func TestReduceMinAxesInputValidation(t *testing.T) {
	op := reduceMinVersions[18]()

	// The axes must be int64.
	_, err := op.ValidateInputs([]*tensor.Tensor{
		ops.TensorWithBackingFixture([]float32{1, 2}, 2),
		ops.TensorWithBackingFixture([]int32{0}, 1),
	})
	assert.NotNil(t, err)

	// Before opset 18 there is no axes input.
	_, err = reduceMinVersions[13]().ValidateInputs([]*tensor.Tensor{
		ops.TensorWithBackingFixture([]float32{1, 2}, 2),
		ops.TensorWithBackingFixture([]int64{0}, 1),
	})
	assert.NotNil(t, err)

	// An axis outside of the input is an error.
	assert.Nil(t, op.Init(ops.EmptyNodeProto()))

	_, err = op.Apply([]*tensor.Tensor{
		ops.TensorWithBackingFixture([]float32{1, 2}, 2),
		ops.TensorWithBackingFixture([]int64{3}, 1),
	})
	assert.NotNil(t, err)
}

func TestReduceMinBool(t *testing.T) {
	data := []bool{true, false, false, false, true, true}

	op := reduceMinVersions[20]()
	assert.Nil(t, op.Init(ops.EmptyNodeProto()))

	inputs, err := op.ValidateInputs([]*tensor.Tensor{
		ops.TensorWithBackingFixture(data, 3, 2),
		tensor.New([]int64{1}, 1),
	})
	assert.Nil(t, err)

	res, err := op.Apply(inputs)
	assert.Nil(t, err)
	assert.Equal(t, tensor.Shape{3, 1}, res[0].Shape())
	assert.Equal(t, []bool{false, false, true}, res[0].Data())

	// Booleans are not supported before opset 20.
	_, err = reduceMinVersions[18]().ValidateInputs([]*tensor.Tensor{ops.TensorWithBackingFixture(data, 3, 2)})
	assert.NotNil(t, err)
}

func TestReduceMinEmptySet(t *testing.T) {
	op := reduceMinVersions[20]()
	assert.Nil(t, op.Init(ops.EmptyNodeProto()))

	// Reducing an axis without elements gives the identity of the reduction.
	res, err := op.Apply([]*tensor.Tensor{
		ops.TensorWithBackingFixture([]float32{}, 2, 0, 4),
		tensor.New([]int64{1}, 1),
	})
	assert.Nil(t, err)
	assert.Equal(t, tensor.Shape{2, 1, 4}, res[0].Shape())

	for _, value := range tensor.Data[float32](res[0]) {
		assert.True(t, math.IsInf(float64(value), 1))
	}

	res, err = op.Apply([]*tensor.Tensor{
		ops.TensorWithBackingFixture([]int32{}, 0, 2),
		tensor.New([]int64{0}, 1),
	})
	assert.Nil(t, err)
	assert.Equal(t, []int32{math.MaxInt32, math.MaxInt32}, res[0].Data())
}
