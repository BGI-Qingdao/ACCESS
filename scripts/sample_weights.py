"""External per-protein/per-EC weights; no feature-cache mutation required."""
import csv
import math


def parse_weights(value, count):
    if value is None or not str(value).strip():
        return [1.0] * count
    values = [float(item.strip()) for item in str(value).split(';')]
    if len(values) == 1:
        values *= count
    if len(values) != count or any(not math.isfinite(w) or w < 0 for w in values):
        raise ValueError('weights must be finite nonnegative numbers: one scalar or one per EC')
    return values


def load_weights(paths):
    result = {}
    for path in (p.strip() for p in str(paths).split(',') if p.strip()):
        with open(path, newline='', encoding='utf-8-sig') as stream:
            reader = csv.DictReader(stream)
            if not {'protein_name','labels'} <= set(reader.fieldnames or []):
                raise ValueError(f'{path}: requires protein_name and labels')
            for row in reader:
                name = row['protein_name'].strip()
                if name in result:
                    continue  # Same first-row policy as preprocessing.
                labels = [ec.strip() for ec in row['labels'].split(';')]
                try:
                    weights = parse_weights(row.get('weights'), len(labels))
                except ValueError as error:
                    raise ValueError(f'{path}: {name}: {error}') from error
                if len(set(labels)) != len(labels):
                    raise ValueError(f'{path}: duplicate EC within {name}')
                result[name] = dict(zip(labels,weights))
    return result


def batch_weights(names, labels, table):
    output = []
    for name, label in zip(names, labels):
        ecs = [ec.strip() for ec in str(label).split(';')]
        if str(name) not in table:
            output.append([1.0]*len(ecs))
            continue
        entry = table[str(name)]
        if set(ecs) != set(entry):
            raise ValueError(f'{name}: external labels differ from cached training labels')
        output.append([entry[ec] for ec in ecs])
    return output
