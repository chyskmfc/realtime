import matplotlib
matplotlib.use('Agg')  # Headless backend
import matplotlib.pyplot as plt
import sys
import os

# Create Plots folder if not exists
if not os.path.exists('Plots'):
    os.makedirs('Plots')

# Custom show function to save instead of showing
show_count = 0
def custom_show(*args, **kwargs):
    global show_count
    show_count += 1
    filename = f"Plots/simulation_output_{show_count}.png"
    plt.savefig(filename, bbox_inches='tight')
    print(f"✅ Plot saved to {filename}")
    plt.close()

plt.show = custom_show

# Now execute the main script
print("🚀 Starting Radar Tracking and Classification Pipeline...")
try:
    with open('elephant_tracker.py', 'r', encoding='utf-8') as f:
        code = f.read()
        exec(code)
    print("\n✅ Pipeline completed successfully!")
except Exception as e:
    print(f"\n❌ Executing pipeline failed: {e}", file=sys.stderr)
    sys.exit(1)
