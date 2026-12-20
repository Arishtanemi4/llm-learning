import pandas as pd

def main ():
    
    # df = pd.read_csv(f"../data/tinyshapspear.txt", delimiter='\t')
    # print(df.head())
    with open("data/tinyshakespeare/input.txt", "r") as f:
        lines = f.readlines()
        # for line in lines:
        #     print(line.strip())

        print("Lines: ", len(lines))
        print("Characters: ", sum(len(line) for line in lines))
        print("Unique Characters: ", len(set("".join(lines))))
        # print("First 200 characters: ", "".join(lines)[:200])
        print("UTF-8 byte-length: ", sum(len(line.encode("utf-8")) for line in lines))

if __name__ == "__main__":
    main()