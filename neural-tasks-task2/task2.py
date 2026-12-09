import os

from task2_gui import launch


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, 'penguins.csv')
    launch(csv_path)


if __name__ == '__main__':
    main()
