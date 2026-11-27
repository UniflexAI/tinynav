"""Adapt TinyNav LightGlue to the TensorRT 8.5 parser and attention layout."""

import argparse
from collections import Counter
from pathlib import Path

import onnx
from onnx import TensorProto, helper, shape_inference


def lower_parser_ops(model: onnx.ModelProto) -> Counter:
    graph = model.graph
    inferred = shape_inference.infer_shapes(model, strict_mode=True)
    tensor_types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*inferred.graph.input, *inferred.graph.value_info)
    }
    producers = {output: node for node in graph.node for output in node.output}
    consumers = Counter(name for node in graph.node for name in node.input)
    consumers.update(value.name for value in graph.output)
    names = set(producers) | set(tensor_types) | {value.name for value in graph.initializer}

    def unique_name(prefix: str) -> str:
        name = prefix
        while name in names:
            name += "_"
        names.add(name)
        return name

    infinity = unique_name("trt85_positive_infinity")
    rewritten, removed_casts = [], set()
    counts = Counter()
    for node in graph.node:
        if node.op_type == "IsInf" and not node.domain:
            source = producers.get(node.input[0])
            if (
                node.attribute or source is None or source.op_type != "Cast"
                or tensor_types.get(source.input[0]) != TensorProto.FLOAT
                or tensor_types.get(node.input[0]) != TensorProto.DOUBLE
            ):
                raise ValueError(f"Unexpected IsInf input or attributes for {node.name}")
            # Widening float32 to float64 preserves infinity.
            absolute = unique_name(f"{node.output[0]}_abs")
            rewritten.extend([
                helper.make_node("Abs", [source.input[0]], [absolute], name=f"{node.name}_Abs"),
                helper.make_node("Equal", [absolute, infinity], node.output, name=node.name),
            ])
            if consumers[node.input[0]] == 1:
                removed_casts.add(node.input[0])
            counts["IsInf"] += 1
        elif node.op_type == "Einsum" and not node.domain:
            equation = helper.get_node_attr_value(node, "equation")
            left, right = node.input
            if equation == b"...id,...jd->...ij":
                transposed = unique_name(f"{node.output[0]}_key_transposed")
                rewritten.append(helper.make_node(
                    "Transpose", [right], [transposed], perm=[0, 1, 3, 2],
                    name=f"{node.name}_Transpose",
                ))
                right = transposed
            elif equation != b"...ij,...jd->...id":
                if b"..." in equation:
                    raise ValueError(f"Unexpected ellipsis equation for {node.name}: {equation!r}")
                rewritten.append(node)
                continue
            rewritten.append(helper.make_node("MatMul", [left, right], node.output, name=node.name))
            counts["Einsum"] += 1
        else:
            rewritten.append(node)

    if counts != {"IsInf": 40, "Einsum": 20}:
        raise ValueError(f"Unexpected LightGlue parser operators: {counts}")
    graph.initializer.append(helper.make_tensor(infinity, TensorProto.FLOAT, [], [float("inf")]))
    del graph.node[:]
    graph.node.extend(node for node in rewritten if not removed_casts.intersection(node.output))
    del graph.value_info[:]
    return counts


def rewrite_attention_directions(model: onnx.ModelProto) -> Counter:
    graph = model.graph
    inferred = shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {
        value.name: tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
        for value in (*inferred.graph.value_info, *inferred.graph.input)
    }
    producers = {value: node for node in graph.node for value in node.output}
    normalizations = {
        (node.op_type, node.input[0]): node for node in graph.node
        if node.op_type in ("Softmax", "LogSoftmax")
    }
    consumers = Counter(value for node in graph.node for value in node.input)
    consumers.update(value.name for value in graph.output)
    edits = {}
    removed = set()
    counts = Counter()
    for reverse in normalizations.values():
        transpose = producers.get(reverse.input[0])
        if transpose is None or transpose.op_type != "Transpose":
            continue
        (forward_input,) = transpose.input
        forward = normalizations.get((reverse.op_type, forward_input))
        if forward is None:
            continue
        shape = shapes[forward_input]
        rank = len(shape)
        swap = list(range(rank - 2)) + [rank - 1, rank - 2]
        axis = helper.get_node_attr_value(forward, "axis") % rank
        if (
            list(helper.get_node_attr_value(transpose, "perm")) != swap
            or axis != rank - 1
            or helper.get_node_attr_value(reverse, "axis") % rank != axis
            or shape[-1] <= 0
            or shape[-2] != shape[-1]
            or consumers[transpose.output[0]] != 1
        ):
            raise ValueError(f"Unexpected paired normalization at {reverse.name}")

        similarity = producers[forward_input]
        contraction = producers[similarity.input[2]] if similarity.op_type == "Where" else similarity
        if contraction.op_type != "Einsum":
            raise ValueError(f"Expected a LightGlue similarity contraction at {contraction.name}")
        equation = b"".join(helper.get_node_attr_value(contraction, "equation").split())
        if equation not in (b"bhid,bhjd->bhij", b"bmd,bnd->bmn"):
            raise ValueError(f"Unsupported contraction: {equation!r}")

        query, key = contraction.input
        p = f"__{forward.name}_paired"
        reverse_logits = f"{p}_reverse_logits"
        reverse_nodes = [
            helper.make_node("Transpose", [query], [f"{p}_query_t"], perm=swap, name=f"{p}_transpose_query"),
            helper.make_node("MatMul", [key, f"{p}_query_t"], [reverse_logits], name=f"{p}_reverse_matmul"),
        ]
        if similarity.op_type == "Where":
            mask, fill, _ = similarity.input
            mask_rank = len(shapes[mask])
            mask_swap = list(range(mask_rank - 2)) + [mask_rank - 1, mask_rank - 2]
            reverse_nodes.extend([
                helper.make_node("Transpose", [mask], [f"{p}_reverse_mask"], perm=mask_swap,
                                 name=f"{p}_transpose_mask"),
                helper.make_node("Where", [f"{p}_reverse_mask", fill, reverse_logits],
                                 [f"{p}_reverse_masked"], name=f"{p}_apply_mask"),
            ])
            reverse_logits = f"{p}_reverse_masked"

        # Stacking query rows keeps each direction's normalization independent in a single operator.
        stack_axis = rank - 2
        sizes = helper.make_tensor(f"{p}_sizes", TensorProto.INT64, [2], shape[-2:])
        graph.initializer.append(sizes)
        edits[forward.name] = reverse_nodes + [
            helper.make_node("Concat", [forward_input, reverse_logits], [f"{p}_logits"],
                             axis=stack_axis, name=f"{p}_stack"),
            helper.make_node(forward.op_type, [f"{p}_logits"], [f"{p}_values"],
                             axis=axis, name=f"{p}_normalize"),
            helper.make_node("Split", [f"{p}_values", sizes.name], [*forward.output, *reverse.output],
                             axis=stack_axis, name=f"{p}_split"),
        ]
        removed.update((transpose.name, reverse.name))
        counts[forward.op_type] += 1

    if counts != {"Softmax": 5, "LogSoftmax": 1}:
        raise ValueError(f"Unexpected LightGlue graph: {counts}")
    nodes = [new for node in graph.node if node.name not in removed for new in edits.get(node.name, [node])]
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error("Choose a separate destination file.")
    model = onnx.load(args.source)
    counts = lower_parser_ops(model)
    counts.update(rewrite_attention_directions(model))
    print(dict(counts))
    onnx.save(model, args.destination)


if __name__ == "__main__":
    main()
