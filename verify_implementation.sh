#!/bin/bash
# Verification script for Haze CLI implementation

echo "=========================================="
echo "Haze CLI Implementation Verification"
echo "=========================================="
echo ""

# Check if haze.py exists
if [ -f "haze.py" ]; then
    echo "✅ haze.py exists"
    echo "   Location: $(pwd)/haze.py"
    echo "   Size: $(wc -c < haze.py) bytes"
    echo "   Lines: $(wc -l < haze.py) lines"
else
    echo "❌ haze.py not found"
    exit 1
fi

# Check if executable
if [ -x "haze.py" ]; then
    echo "✅ haze.py is executable"
else
    echo "⚠️  haze.py is not executable (run: chmod +x haze.py)"
fi

echo ""

# Check Python syntax
echo "Checking Python syntax..."
python -m py_compile haze.py 2>/dev/null
if [ $? -eq 0 ]; then
    echo "✅ Python syntax valid"
else
    echo "❌ Python syntax errors found"
    exit 1
fi

echo ""

# Check Python version
echo "Python version:"
python --version
echo ""

# Check supporting files
echo "Checking supporting files..."

FILES=(
    "haze/indicators/__init__.py"
    "haze/models/m4promax.py"
    "HAZE_CLI_USAGE.md"
    "HAZE_QUICKSTART.md"
    "IMPLEMENTATION_SUMMARY.md"
)

for file in "${FILES[@]}"; do
    if [ -f "$file" ]; then
        echo "✅ $file"
    else
        echo "⚠️  $file not found"
    fi
done

echo ""

# List Haze-specific functions
echo "Haze-specific command handlers:"
grep "^def start_" haze.py | sed 's/def /  - /' | sed 's/(.*$//'

echo ""

# Check AVAILABLE_INDICATORS
echo "Registered pySFG indicators:"
grep -A 5 "AVAILABLE_INDICATORS = {" haze/indicators/__init__.py | grep '"' | sed 's/^/  - /'

echo ""

# File structure summary
echo "File structure:"
echo "  haze.py                    $(wc -l < haze.py) lines"
echo "  HAZE_CLI_USAGE.md          $(wc -l < HAZE_CLI_USAGE.md) lines"
echo "  HAZE_QUICKSTART.md         $(wc -l < HAZE_QUICKSTART.md) lines"
echo "  IMPLEMENTATION_SUMMARY.md  $(wc -l < IMPLEMENTATION_SUMMARY.md) lines"

echo ""
echo "=========================================="
echo "Verification Complete"
echo "=========================================="
echo ""
echo "Quick start:"
echo "  ./haze.py info"
echo "  ./haze.py validate-sfg --list"
echo "  ./haze.py --help"
echo ""
