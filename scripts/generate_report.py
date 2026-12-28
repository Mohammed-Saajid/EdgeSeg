import argparse

from edgeseg.reporting import generate_report


def main():
    parser = argparse.ArgumentParser(description='Generate a Markdown report from MLflow runs')
    parser.add_argument('--training-run-id', required=True)
    parser.add_argument('--evaluation-run-id')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    path = generate_report(args.training_run_id, args.output, args.evaluation_run_id)
    print(path)


if __name__ == '__main__':
    main()
