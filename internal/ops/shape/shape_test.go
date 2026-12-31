package shape

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

func TestShapeInit(t *testing.T) {
	s := &Shape{}

	// Before opset 15 'shape' does not have any attributes, so we pass in nil. This
	// should not fail initializing the shape operator.
	err := s.Init(nil)
	assert.Nil(t, err)
}

func TestShapeInitAttributes(t *testing.T) {
	attrs := &onnx.NodeProto{Attribute: []*onnx.AttributeProto{
		{Name: "start", I: 1},
		{Name: "end", I: -1},
	}}

	shape, ok := shapeVersions[15]().(*Shape)
	assert.True(t, ok)
	assert.Nil(t, shape.Init(attrs))
	assert.Equal(t, 1, shape.start)
	assert.Equal(t, -1, *shape.end)

	// Without attributes the whole shape is selected.
	shape, ok = shapeVersions[15]().(*Shape)
	assert.True(t, ok)
	assert.Nil(t, shape.Init(ops.EmptyNodeProto()))
	assert.Equal(t, 0, shape.start)
	assert.Nil(t, shape.end)

	// The attributes do not exist before opset 15.
	old := shapeVersions[13]()
	assert.Equal(t, ops.ErrInvalidAttribute("start", old), old.Init(attrs))

	unknown := shapeVersions[15]()
	err := unknown.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{{Name: "unknown"}}})
	assert.Equal(t, ops.ErrInvalidAttribute("unknown", unknown), err)
}

func TestShape(t *testing.T) {
	tests := []struct {
		version    int64
		inputShape []int
		expected   []int64
	}{
		{
			1,
			[]int{1, 2, 3, 4},
			[]int64{1, 2, 3, 4},
		},
		{
			13,
			[]int{2, 3},
			[]int64{2, 3},
		},
		{
			15,
			[]int{2, 3, 4},
			[]int64{2, 3, 4},
		},
	}

	for _, test := range tests {
		shape := shapeVersions[test.version]()
		inputs := []*tensor.Tensor{
			ops.Float32TensorFixture(test.inputShape...),
		}

		res, err := shape.Apply(inputs)
		assert.Nil(t, err)
		assert.Equal(t, test.expected, res[0].Data())
	}
}

func TestShapeStartEnd(t *testing.T) {
	attr := func(name string, value int64) *onnx.AttributeProto {
		return &onnx.AttributeProto{Name: name, I: value}
	}

	tests := []struct {
		attrs    []*onnx.AttributeProto
		expected []int64
	}{
		{[]*onnx.AttributeProto{attr("start", 1)}, []int64{3, 4}},
		{[]*onnx.AttributeProto{attr("start", -1)}, []int64{4}},
		{[]*onnx.AttributeProto{attr("end", 1)}, []int64{2}},
		{[]*onnx.AttributeProto{attr("end", -1)}, []int64{2, 3}},
		{[]*onnx.AttributeProto{attr("start", 1), attr("end", 2)}, []int64{3}},
		{[]*onnx.AttributeProto{attr("start", 1), attr("end", -1)}, []int64{3}},
		{[]*onnx.AttributeProto{attr("start", 0), attr("end", 3)}, []int64{2, 3, 4}},
		// Axes outside of the shape are clamped.
		{[]*onnx.AttributeProto{attr("start", -10)}, []int64{2, 3, 4}},
		{[]*onnx.AttributeProto{attr("end", 10)}, []int64{2, 3, 4}},
		{[]*onnx.AttributeProto{attr("start", 10)}, []int64{}},
		{[]*onnx.AttributeProto{attr("end", -10)}, []int64{}},
		// A start that is not before the end gives an empty shape.
		{[]*onnx.AttributeProto{attr("start", 2), attr("end", 2)}, []int64{}},
		{[]*onnx.AttributeProto{attr("start", 2), attr("end", 1)}, []int64{}},
	}

	for _, test := range tests {
		for _, version := range []int64{15, 19} {
			shape := shapeVersions[version]()
			assert.Nil(t, shape.Init(&onnx.NodeProto{Attribute: test.attrs}))

			res, err := shape.Apply([]*tensor.Tensor{ops.Float32TensorFixture(2, 3, 4)})
			assert.Nil(t, err)
			assert.Equal(t, tensor.Shape{len(test.expected)}, res[0].Shape())
			assert.Equal(t, test.expected, tensor.Data[int64](res[0]))
		}
	}
}

func TestInputValidationShape(t *testing.T) {
	tests := []struct {
		version int64
		inputs  []*tensor.Tensor
		err     error
	}{
		{
			1,
			[]*tensor.Tensor{ops.TensorWithBackingFixture([]uint32{3, 4}, 2)},
			nil,
		},
		{
			13,
			[]*tensor.Tensor{ops.TensorWithBackingFixture([]float32{3, 4}, 2)},
			nil,
		},
		{
			13,
			[]*tensor.Tensor{},
			ops.ErrInvalidInputCount(0, shape13BaseOpFixture()),
		},
	}

	for _, test := range tests {
		shape := shapeVersions[test.version]()
		validated, err := shape.ValidateInputs(test.inputs)

		assert.Equal(t, test.err, err)

		if test.err == nil {
			assert.Equal(t, test.inputs, validated)
		}
	}
}

func shape13BaseOpFixture() ops.BaseOperator {
	return ops.NewBaseOperator(13, 1, 1, shapeTypeConstraints, "shape")
}
