        print(
            f"Wrote {fname}  stretch_range=[{edges[0]:.6g},{edges[-1]:.6g}]  "
            f"scale={scale}"
        )
    print("---")
    print("Terracotta colormap= names omit _rgba, e.g. planette_t2m_anom_w")
    print("Files written:", len(PERIODS))
if __name__ == "__main__":
    main()
