from ltx_video.inference import infer_batched, InferenceConfigBatched
import torch
import argparse
import csv
import time


def get_gpu_memory_info():
    """Get current GPU memory usage information."""
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        allocated = torch.cuda.memory_allocated(device) / 1024**3  # GB
        reserved = torch.cuda.memory_reserved(device) / 1024**3  # GB
        return {
            "gpu_device": device,
            "allocated_gb": round(allocated, 2),
            "reserved_gb": round(reserved, 2),
        }
    else:
        return {"gpu_device": None, "allocated_gb": 0.0, "reserved_gb": 0.0}


def run_single_experiment(
    height=600, width=800, frame_rate=25, num_frames=25, batch_size=2
):
    """Run a single inference experiment and return memory usage results."""
    # Define the parameters (replace with actual values)
    PROMPT = "A beautiful sunset over the ocean"
    NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"
    IMAGE_PATH = "temp/input.png"  # Replace with actual image path
    SEED = 171198

    # Define individual configurations - create batch_size copies
    configs = [(PROMPT, IMAGE_PATH, 0) for _ in range(batch_size)]

    # Unzip to get the lists
    prompts, media_paths, start_frames = zip(*configs)

    # Create the inference configuration
    config = InferenceConfigBatched(
        prompts=list(prompts),
        negative_prompts=NEGATIVE_PROMPT,
        conditioning_media_paths_list=[list(media_paths)],
        conditioning_start_frames_list=[list(start_frames)],
        height=height,
        width=width,
        frame_rate=frame_rate,
        num_frames=num_frames,
        seed=SEED,
        pipeline_config="configs/ltxv-2b-0.9.8-distilled.yaml",
    )

    # Record memory before inference
    memory_before = get_gpu_memory_info()

    # Run the inference
    start_time = time.time()
    try:
        infer_batched(config=config)
        success = True
        error_message = None
        end_time = time.time()
    except torch.cuda.OutOfMemoryError as e:
        success = False
        error_message = "CUDA out of memory"
        end_time = time.time()
        print(f"OOM error occurred: {e}")
    except Exception as e:
        success = False
        error_message = str(e)
        end_time = time.time()
        print(f"Error occurred: {e}")

    # Record memory after inference
    memory_after = get_gpu_memory_info()

    return {
        "height": height,
        "width": width,
        "frame_rate": frame_rate,
        "num_frames": num_frames,
        "batch_size": batch_size,
        "inference_time_seconds": round(end_time - start_time, 2) if success else None,
        "memory_before_allocated_gb": memory_before["allocated_gb"],
        "memory_before_reserved_gb": memory_before["reserved_gb"],
        "memory_after_allocated_gb": memory_after["allocated_gb"] if success else None,
        "memory_after_reserved_gb": memory_after["reserved_gb"] if success else None,
        "memory_peak_allocated_gb": (
            max(memory_before["allocated_gb"], memory_after["allocated_gb"])
            if success
            else memory_before["allocated_gb"]
        ),
        "memory_peak_reserved_gb": (
            max(memory_before["reserved_gb"], memory_after["reserved_gb"])
            if success
            else memory_before["reserved_gb"]
        ),
        "success": success,
        "error_message": error_message,
    }


def main(input_csv="experiments.csv", output_csv="results.csv"):
    """Read experiments from CSV and write results to output CSV."""
    results = []

    try:
        with open(input_csv, "r", newline="") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                torch.cuda.empty_cache()
                print(f"Running experiment: {row}")

                # Convert string values to appropriate types
                params = {
                    "height": int(row.get("height", 600)),
                    "width": int(row.get("width", 800)),
                    "frame_rate": int(row.get("frame_rate", 25)),
                    "num_frames": int(row.get("num_frames", 25)),
                    "batch_size": int(row.get("batch_size", 2)),
                }

                torch.cuda.memory._record_memory_history()
                result = run_single_experiment(**params)
                torch.cuda.memory._dump_snapshot(
                    f"temp/memory_snapshot_{len(results)}.pickle"
                )

                results.append(result)
                status = (
                    "SUCCESS"
                    if result["success"]
                    else f"FAILED ({result['error_message']})"
                )
                print(f"Completed: {status} - {result}")

    except FileNotFoundError:
        print(f"Input CSV file '{input_csv}' not found. Creating a sample file...")
        create_sample_csv(input_csv)
        print(
            f"Created sample CSV file. Please edit '{input_csv}' with your experiments and run again."
        )
        return

    # Write results to output CSV
    if results:
        fieldnames = results[0].keys()
        with open(output_csv, "w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"Results written to '{output_csv}'")
    else:
        print("No experiments were run.")


def create_sample_csv(filename):
    """Create a sample CSV file with example experiments."""
    sample_experiments = [
        {
            "height": 600,
            "width": 800,
            "frame_rate": 25,
            "num_frames": 25,
            "batch_size": 1,
        },
        {
            "height": 600,
            "width": 800,
            "frame_rate": 25,
            "num_frames": 25,
            "batch_size": 2,
        },
        {
            "height": 720,
            "width": 1280,
            "frame_rate": 30,
            "num_frames": 49,
            "batch_size": 1,
        },
        {
            "height": 480,
            "width": 640,
            "frame_rate": 24,
            "num_frames": 24,
            "batch_size": 4,
        },
    ]

    fieldnames = ["height", "width", "frame_rate", "num_frames", "batch_size"]
    with open(filename, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_experiments)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run LTX Video inference experiments from CSV"
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        default="experiments.csv",
        help="Path to input CSV file with experiment configurations (default: experiments.csv)",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="results.csv",
        help="Path to output CSV file for results (default: results.csv)",
    )

    args = parser.parse_args()
    main(input_csv=args.input_csv, output_csv=args.output_csv)
