#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$RECIPE_DIR/../.." && pwd)
destination="$PREFIX/share/access"
mkdir -p "$destination"
cd "$repo"
find access data inference scripts training -type f -name '*.py' -exec cp --parents -t "$destination" {} +
install -Dm644 rosetta/features.xml "$destination/rosetta/features.xml"
install -Dm644 inference/ec_protein_counts.csv "$destination/inference/ec_protein_counts.csv"
install -Dm644 LICENSE "$SRC_DIR/LICENSE"
install -Dm644 "$RECIPE_DIR/installed_cli.py" "$destination/installed_cli.py"

for command in access-predict access-prepare access-train; do
    install -Dm755 "$RECIPE_DIR/access-command" "$PREFIX/bin/$command"
done
